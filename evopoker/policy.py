"""Phenotype-to-action mapping for evolved Hold'em policies."""

from __future__ import annotations

import json
import math
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

from .equity import (_sample_equity, draw_outs, postflop_equity,
                     preflop_class, preflop_strength)

_SPEC_PATH = Path(__file__).with_name("genome_spec.json")
with _SPEC_PATH.open(encoding="utf-8") as _file:
    _GENOME_SPEC = json.load(_file)
STRATEGY_GENES = tuple(
    gene["name"]
    for chromosome in _GENOME_SPEC["chromosomes"] if chromosome.get("strategy")
    for gene in chromosome["genes"]
)

_POSTFLOP_CALL_EQUITY_FLOOR = 0.05
_POSTFLOP_TERMINAL_CALL_TOLERANCE = 0.03
_PREFLOP_CALL_EQUITY_SAMPLES = 1024


def _cutoff(top_fraction: float) -> float:
    return 1.0 - max(0.0, min(1.0, top_fraction))


def _is_speculative_overlimp(hole: tuple[int, int]) -> bool:
    """Small pairs and suited ace/connected hands have multiway value."""
    label = preflop_class(hole)
    if len(label) == 2:
        return label[0] == label[1] and label[0] in "2345678"
    if not label.endswith("s"):
        return False
    high, low = label[0], label[1]
    if high == "A":
        return True
    ranks = "23456789TJQKA"
    return ranks.index(high) >= ranks.index("7") and ranks.index(high) - ranks.index(low) <= 2


def _is_draw(hole: tuple[int, int], board: tuple[int, ...]) -> bool:
    return bool(draw_outs(hole, board))


def _postflop_in_position(obs: dict[str, Any]) -> bool:
    """Whether hero is last to act among players who can act this street."""
    players = obs.get("players", ())
    hero_id = str(obs.get("seat_id", ""))
    if not players:
        # Keep hand-built observations useful for policy callers that omit the
        # engine's public seat list. Real engine observations always use the
        # action-order calculation below.
        return obs.get("position") == "BTN"

    button = next((i for i, player in enumerate(players)
                   if player.get("position") == "BTN"), None)
    if button is None and len(players) == 2:
        # Heads-up labels the button as SB.
        button = next((i for i, player in enumerate(players)
                       if player.get("position") == "SB"), None)
    hero = next((i for i, player in enumerate(players)
                 if str(player.get("id", "")) == hero_id), None)
    if button is None or hero is None:
        return obs.get("position") == "BTN"

    order = [(button + offset) % len(players) for offset in range(1, len(players) + 1)]
    can_act = [index for index in order
               if players[index].get("in_hand", False)
               and not players[index].get("all_in", False)
               and float(players[index].get("stack", 1.0)) > 1e-12]
    return len(can_act) >= 2 and can_act[-1] == hero


def _facing_cbet(obs: dict[str, Any], history: list[dict[str, Any]],
                 preflop_aggressor: Any, hero_id: str) -> bool:
    """Recognize a live flop or delayed-turn c-bet by the preflop raiser."""
    street = obs.get("street")
    if street not in {"flop", "turn"} or preflop_aggressor in (None, hero_id):
        return False
    if street == "turn" and any(
            action.get("street") == "flop"
            and action.get("action") in {"bet", "raise", "all_in", "jam"}
            for action in obs.get("action_history", ())):
        # A turn wager after a flop c-bet is a barrel, not a delayed c-bet.
        return False

    aggression = [action for action in history
                  if action.get("action") in {"bet", "raise", "all_in", "jam"}]
    if len(aggression) != 1:
        return False
    first_bet = aggression[0]
    if (first_bet.get("seat_id") != preflop_aggressor
            or first_bet.get("action") not in {"bet", "raise"}):
        return False
    bettor = next((player for player in obs.get("players", ())
                   if str(player.get("id", "")) == str(preflop_aggressor)), None)
    return not (bettor and (bettor.get("all_in", False)
                            or float(bettor.get("stack", 1.0)) <= 1e-12))


def _postflop_spr(obs: dict[str, Any], pot: float, call_amount: float) -> float:
    """Return start-of-street effective SPR against the deepest active villain."""
    players = obs.get("players", ())
    hero_id = obs.get("seat_id")
    hero_contribution = float(obs.get("round_contribution", 0.0))
    if players and all("round_contribution" in player for player in players):
        street_contributions = sum(float(player["round_contribution"]) for player in players)
        start_pot = max(1.0, pot - street_contributions)
        hero_contribution = next((float(player["round_contribution"]) for player in players
                                  if player.get("id") == hero_id), hero_contribution)
    else:
        start_pot = max(1.0, pot - call_amount)

    hero_start = float(obs["stack"]) + hero_contribution
    opponent_starts = [float(player.get("stack", 0.0))
                       + float(player.get("round_contribution", 0.0))
                       for player in players
                       if player.get("in_hand") and player.get("id") != hero_id
                       and (float(player.get("stack", 0.0))
                            + float(player.get("round_contribution", 0.0))) > 1e-12]
    effective_stack = min(hero_start, max(opponent_starts)) if opponent_starts else hero_start
    return effective_stack / start_pot


def _post_call_effective_spr(obs: dict[str, Any], pot: float,
                             call_amount: float) -> float:
    """Return the stack-to-pot ratio still available for future betting.

    A hero call reduces hero's remaining stack. Each opponent's public stack is
    reduced by any call still owed on the current street. For each opponent,
    the denominator includes the pot after both calls; the deepest remaining
    effective ratio is the largest per-opponent value.
    """
    if obs.get("street") == "river":
        return 0.0
    hero_stack = max(0.0, float(obs.get("stack", 0.0)))
    hero_call = min(hero_stack, max(0.0, call_amount))
    hero_remaining = hero_stack - hero_call
    if hero_remaining <= 1e-12:
        return 0.0
    hero_id = obs.get("seat_id")
    current_bet = float(obs.get("current_bet", 0.0))
    effective_spr = 0.0
    for player in obs.get("players", ()):
        if (not player.get("in_hand") or player.get("id") == hero_id
                or player.get("all_in", False)):
            continue
        opponent_stack = max(0.0, float(player.get("stack", 0.0)))
        if opponent_stack <= 1e-12:
            continue
        owed = max(0.0, current_bet - float(player.get("round_contribution", 0.0)))
        opponent_call = min(opponent_stack, owed)
        opponent_remaining = opponent_stack - opponent_call
        effective_behind = min(hero_remaining, opponent_remaining)
        if effective_behind <= 1e-12:
            continue
        pot_after_calls = pot + hero_call + opponent_call
        effective_spr = max(effective_spr,
                            effective_behind / max(1e-12, pot_after_calls))
    return effective_spr


def _postflop_call_amount(obs: dict[str, Any]) -> float:
    """Return the amount hero can actually put in to call this wager."""
    call_amount = max(0.0, float(obs.get("call_amount", 0.0)))
    hero_stack = max(0.0, float(obs.get("stack", call_amount)))
    return min(call_amount, hero_stack)


def _postflop_pot_odds(obs: dict[str, Any]) -> float:
    """Compute pot odds using the amount hero can actually call."""
    call_amount = _postflop_call_amount(obs)
    pot = max(0.0, float(obs.get("pot", 0.0)))
    if call_amount <= 1e-12:
        return 0.0
    hero_stack = max(0.0, float(obs.get("stack", call_amount)))
    hero_is_all_in = hero_stack - call_amount <= 1e-12
    if _postflop_all_in_river_with_pending(obs, call_amount):
        expected_price = _postflop_all_in_river_price(obs, call_amount)
        if expected_price is not None:
            return expected_price
    if hero_is_all_in or _postflop_call_is_terminal(obs):
        eligible_pot = _postflop_eligible_pot_after_call(obs, call_amount)
        if eligible_pot is not None and eligible_pot > 1e-12:
            return min(1.0, call_amount / eligible_pot)
    return call_amount / max(1e-12, pot + call_amount)


def _postflop_all_in_river_with_pending(obs: dict[str, Any],
                                       call_amount: float | None = None) -> bool:
    if obs.get("street") != "river":
        return False
    if call_amount is None:
        call_amount = _postflop_call_amount(obs)
    hero_stack = max(0.0, float(obs.get("stack", 0.0)))
    return (call_amount > 1e-12 and hero_stack - call_amount <= 1e-12
            and _other_player_owes_action(obs))


def _postflop_all_in_river_scenarios(
        obs: dict[str, Any], call_amount: float
) -> list[tuple[float, float, tuple[str, ...]]] | None:
    """List fold/call outcomes as (probability, eligible pot, live opponents)."""
    players = obs.get("players", ())
    if not players or not all("contribution" in player for player in players):
        return None
    contributions = [max(0.0, float(player["contribution"])) for player in players]
    pot = max(0.0, float(obs.get("pot", 0.0)))
    if abs(sum(contributions) - pot) > max(1e-9, pot * 1e-9):
        return None
    hero_id = str(obs.get("seat_id", ""))
    hero_index = next((i for i, player in enumerate(players)
                       if str(player.get("id", "")) == hero_id), None)
    if hero_index is None:
        return None
    current_bet = float(obs.get("current_bet", 0.0))
    pending = []
    for i, player in enumerate(players):
        if (i == hero_index or not player.get("in_hand", False)
                or player.get("all_in", False)):
            continue
        stack = max(0.0, float(player.get("stack", 0.0)))
        owed = max(0.0, current_bet - float(player.get("round_contribution", 0.0)))
        if stack > 1e-12 and owed > 1e-12:
            pending.append((i, min(stack, owed)))
    if not pending:
        return None

    stats = obs.get("opponent_stats", {})
    call_probabilities = []
    for index, _amount in pending:
        player_id = str(players[index].get("id", ""))
        row = stats.get(player_id, {})
        opportunities = max(0.0, float(row.get("faced_bet", 0.0)))
        if opportunities <= 0.0:
            fold_probability = 0.5
        else:
            observed_folds = float(row.get(
                "folds_to_bet",
                opportunities * max(0.0, min(1.0, float(row.get("fold_to_bet", 0.5)))),
            ))
            observed_folds = max(0.0, min(opportunities, observed_folds))
            # Smooth actual response opportunities, not all hands played.
            fold_probability = (observed_folds + 8.0 * 0.5) / (opportunities + 8.0)
        call_probabilities.append(1.0 - fold_probability)

    hero_after = contributions[hero_index] + call_amount
    scenarios = []
    for mask in range(1 << len(pending)):
        probability = 1.0
        added_calls: dict[int, float] = {}
        calling_ids = set()
        for bit, ((index, amount), call_probability) in enumerate(
                zip(pending, call_probabilities)):
            calls = bool(mask & (1 << bit))
            probability *= call_probability if calls else 1.0 - call_probability
            if calls:
                added_calls[index] = amount
                calling_ids.add(str(players[index].get("id", "")))
        if probability <= 1e-12:
            continue
        eligible_pot = 0.0
        for index, contribution in enumerate(contributions):
            contribution_after = contribution + (call_amount if index == hero_index else
                                                  added_calls.get(index, 0.0))
            eligible_pot += min(contribution_after, hero_after)
        opponent_ids = tuple(
            str(player.get("id", "")) for i, player in enumerate(players)
            if i != hero_index and player.get("in_hand", False)
            and (i not in {pending_index for pending_index, _ in pending}
                 or str(player.get("id", "")) in calling_ids)
        )
        if eligible_pot > 1e-12:
            scenarios.append((probability, eligible_pot, opponent_ids))
    return scenarios or None


def _postflop_all_in_river_price(obs: dict[str, Any],
                                 call_amount: float) -> float | None:
    scenarios = _postflop_all_in_river_scenarios(obs, call_amount)
    if scenarios is None:
        return None
    expected_eligible_pot = sum(probability * eligible_pot
                                for probability, eligible_pot, _opponents in scenarios)
    return min(1.0, call_amount / max(1e-12, expected_eligible_pot))


def _range_strength_for_ids(obs: dict[str, Any], opponent_ids: tuple[str, ...]) -> float:
    stats = obs.get("opponent_stats", {})
    rows = [stats[opponent_id] for opponent_id in opponent_ids
            if opponent_id in stats and int(stats[opponent_id].get("hands", 0)) >= 2]
    if not rows:
        return 0.0
    vpip = sum(float(row.get("vpip", 0.0)) for row in rows) / len(rows)
    pfr = sum(float(row.get("pfr", 0.0)) for row in rows) / len(rows)
    return max(0.0, min(1.0, (0.28 - vpip) * 2.2 + (pfr - 0.10) * 0.35))


def _postflop_all_in_river_bettor_ids(obs: dict[str, Any]) -> tuple[str, ...]:
    """Identify the player whose wager hero is calling, independent of callers."""
    players = obs.get("players", ())
    hero_id = str(obs.get("seat_id", ""))
    current_bet = float(obs.get("current_bet", 0.0))
    aggressive = {"bet", "raise", "all_in", "jam"}
    history = [action for action in obs.get("action_history", ())
               if action.get("street") == "river"
               and action.get("action") in aggressive
               and float(action.get("current_bet", 0.0)) + 1e-12 >= current_bet]
    if history:
        latest = history[-1]
        bettor_id = latest.get("seat_id")
        if bettor_id is None and isinstance(latest.get("seat"), int):
            seat = latest["seat"]
            if 0 <= seat < len(players):
                bettor_id = players[seat].get("id")
        if bettor_id is not None and str(bettor_id) != hero_id:
            return (str(bettor_id),)
    # Hand-built observations may omit the trace. A live player already at the
    # current contribution level has put in the wager; pending callers have not.
    return tuple(str(player.get("id", "")) for player in players
                 if str(player.get("id", "")) != hero_id
                 and player.get("in_hand", False)
                 and float(player.get("round_contribution", 0.0)) + 1e-12 >= current_bet)


def _postflop_eligible_pot_after_call(obs: dict[str, Any], call_amount: float) -> float | None:
    """Return the pot hero can win after calling, excluding unmatched chips."""
    players = obs.get("players", ())
    if not players or not all("contribution" in player for player in players):
        return None
    pot = max(0.0, float(obs.get("pot", 0.0)))
    contributions = [max(0.0, float(player["contribution"])) for player in players]
    if abs(sum(contributions) - pot) > max(1e-9, pot * 1e-9):
        # Hand-built observations may omit complete contribution totals. Keep
        # their established pot-odds behavior unless the public totals agree.
        return None
    hero_id = obs.get("seat_id")
    hero_index = next((index for index, player in enumerate(players)
                       if player.get("id") == hero_id), None)
    if hero_index is None:
        return None
    hero_before_call = contributions[hero_index]
    hero_after_call = max(0.0, hero_before_call) + call_amount
    eligible_pot = hero_after_call
    for index, contribution in enumerate(contributions):
        if index != hero_index:
            eligible_pot += min(contribution, hero_after_call)
    return eligible_pot


def _postflop_call_floor(pot_odds: float) -> float:
    """Minimum equity for any postflop call override or threshold."""
    odds = max(0.0, min(1.0, float(pot_odds)))
    return max(_POSTFLOP_CALL_EQUITY_FLOOR, odds * 0.5)


def _other_player_owes_action(obs: dict[str, Any]) -> bool:
    """Whether another live player still owes a response to the current bet."""
    players = obs.get("players", ())
    hero_id = obs.get("seat_id")
    if not players or not any(player.get("id") == hero_id for player in players):
        # Without a complete player view, do not assume a strict showdown price.
        return True
    current_bet = float(obs.get("current_bet", 0.0))
    for player in players:
        if player.get("id") == hero_id:
            continue
        if not player.get("in_hand", False) or player.get("all_in", False):
            continue
        if max(0.0, float(player.get("stack", 0.0))) <= 1e-12:
            continue
        contributed = float(player.get("round_contribution", 0.0))
        if contributed + 1e-12 < current_bet:
            return True
    return False


def _postflop_call_is_terminal(obs: dict[str, Any]) -> bool:
    """Whether calling leaves no chips available for future betting."""
    if obs.get("street") == "river":
        # A river call that exhausts hero's stack closes hero's decisions even
        # if another player acts afterward; their fold/call outcomes are priced
        # separately by the all-in river helpers.
        river_call = _postflop_call_amount(obs)
        hero_stack = max(0.0, float(obs.get("stack", 0.0)))
        if river_call > 1e-12 and hero_stack - river_call <= 1e-12:
            return True
        return not _other_player_owes_action(obs)

    hero_stack = max(0.0, float(obs.get("stack", 0.0)))
    call_amount = _postflop_call_amount(obs)
    if hero_stack - call_amount <= 1e-12:
        return True
    players = obs.get("players", ())
    if not players:
        return False
    hero_id = obs.get("seat_id")
    current_bet = float(obs.get("current_bet", 0.0))
    for player in players:
        if not player.get("in_hand") or player.get("id") == hero_id:
            continue
        if player.get("all_in", False):
            continue
        stack = max(0.0, float(player.get("stack", 0.0)))
        if stack <= 1e-12:
            continue
        owed = max(0.0, current_bet - float(player.get("round_contribution", 0.0)))
        if stack - min(stack, owed) > 1e-12:
            return False
    return True


def _postflop_raise_is_unmatchable_call(obs: dict[str, Any]) -> bool:
    """Whether a raise request while facing a wager will be converted to a call."""
    if float(obs.get("call_amount", 0.0)) <= 1e-12:
        return False
    if not obs.get("can_raise", False):
        return True
    players = obs.get("players", ())
    if not players:
        return False
    hero_id = obs.get("seat_id")
    current_bet = float(obs.get("current_bet", 0.0))
    for player in players:
        if (not player.get("in_hand") or player.get("id") == hero_id
                or player.get("all_in", False)):
            continue
        stack = max(0.0, float(player.get("stack", 0.0)))
        max_to = float(player.get("round_contribution", 0.0)) + stack
        if max_to > current_bet + 1e-12:
            return False
    return True


def _committed_preflop_players(obs: dict[str, Any]) -> list[dict[str, Any]] | None:
    players = obs.get("players", ())
    if not players:
        return None
    hero_id = obs.get("seat_id")
    current_bet = float(obs.get("current_bet", 0.0))
    committed = []
    for player in players:
        if not player.get("in_hand") or player.get("id") == hero_id:
            continue
        stack = max(0.0, float(player.get("stack", 0.0)))
        round_contribution = float(player.get("round_contribution", 0.0))
        if (player.get("all_in", False) or stack <= 1e-12
                or round_contribution + 1e-12 >= current_bet):
            committed.append(player)
    return committed


def _committed_preflop_opponents(obs: dict[str, Any]) -> int:
    """Count opponents already committed to the wager being called."""
    players = _committed_preflop_players(obs)
    if players is None:
        return max(1, int(obs.get("active_opponents", 1)))
    return max(1, len(players))


def _canonical_preflop_hole(hole: tuple[int, int]) -> tuple[int, int]:
    """Map a preflop hand class to one representative combo for equity caching."""
    label = preflop_class(hole)
    rank_values = "23456789TJQKA"
    high, low = rank_values.index(label[0]), rank_values.index(label[1])
    if high == low:
        cards = (high, 13 + low)
    elif label.endswith("s"):
        cards = (high, low)
    else:
        cards = (high, 13 + low)
    return tuple(sorted(cards))


@lru_cache(maxsize=8192)
def _cached_preflop_call_equity(hole: tuple[int, int], opponents: int,
                                range_strength: float) -> float:
    equity, _standard_error = _sample_equity(
        hole, (), opponents, range_strength, _PREFLOP_CALL_EQUITY_SAMPLES)
    return equity


def _postflop_call_min_equity(obs: dict[str, Any], pot_odds: float,
                              call_margin_gene: float) -> float:
    """Apply a near-break-even floor when a call ends all future betting.

    The permissive end of ``post_call_margin`` controls at most three points
    of equity slack; ordinary nonterminal calls keep their existing floor.
    """
    floor = _postflop_call_floor(pot_odds)
    if _postflop_call_is_terminal(obs):
        gene = max(0.0, min(1.0, float(call_margin_gene)))
        tolerance = _POSTFLOP_TERMINAL_CALL_TOLERANCE * (1.0 - gene)
        floor = max(floor, max(0.0, float(pot_odds) - tolerance))
    return floor


def _postflop_call_threshold(pot_odds: float, margin: float) -> float:
    """Price a postflop call without allowing margins to erase the price."""
    odds = max(0.0, min(1.0, float(pot_odds)))
    return min(0.99, max(_postflop_call_floor(odds), odds + margin))


class GenomePolicy:
    """A poker policy whose inputs are exactly the strategy genes.

    Missing and extra keys are rejected so a broken biology/genome contract is
    caught at construction instead of silently changing play strength.
    """

    __slots__ = ("phenotype", "load_noise", "opponent_stats", "_loss_pressure",
                 "_opponent_cache_key", "_opponent_cache_value",
                 "_last_postflop_call_equity")

    def __init__(self, phenotype: dict[str, float], load_noise: float = 0.0):
        if not isinstance(phenotype, dict):
            raise TypeError("phenotype must be a dict[str, float]")
        missing = set(STRATEGY_GENES) - phenotype.keys()
        unknown = phenotype.keys() - set(STRATEGY_GENES)
        if missing or unknown:
            raise ValueError(f"phenotype gene mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}")
        values: dict[str, float] = {}
        for name in STRATEGY_GENES:
            try:
                value = float(phenotype[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"gene {name} must be numeric") from exc
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"gene {name} must be in [0,1]")
            values[name] = value
        if not 0.0 <= float(load_noise) <= 1.0:
            raise ValueError("load_noise must be in [0,1]")
        self.phenotype = values
        self.load_noise = float(load_noise)
        self.opponent_stats: dict[str, dict[str, float]] = {}
        self._loss_pressure = 0.0
        self._opponent_cache_key: tuple[Any, ...] | None = None
        self._opponent_cache_value: tuple[bool, bool, bool, float, float] | None = None
        self._last_postflop_call_equity: float | None = None

    def set_opponent_stats(self, stats: dict[str, dict[str, float]]) -> None:
        self.opponent_stats = {str(key): dict(value) for key, value in stats.items()}
        self._opponent_cache_key = None
        self._opponent_cache_value = None

    def observe_result(self, net_bb: float) -> None:
        # Small, decaying loss memory gives the tilt gene a bounded influence.
        self._loss_pressure = max(0.0, min(1.0, self._loss_pressure * 0.68 + (0.48 if net_bb < -3 else 0.0)))

    def _g(self, name: str) -> float:
        return self.phenotype[name]

    def _read_opponents(self, obs: dict[str, Any]) -> tuple[bool, bool, bool, float, float]:
        players = obs.get("players", ())
        live_ids = tuple(sorted(str(player["id"]) for player in players
                                if player.get("in_hand") and player.get("id") != obs.get("seat_id")))
        if not players:
            live_ids = tuple(sorted(key for key in obs.get("opponent_stats", {})
                                    if key != obs.get("seat_id")))
        stats = obs.get("opponent_stats", {})
        signature = tuple((key, *(float(stats[key].get(name, 0.0)) for name in
                                  ("hands", "vpip", "pfr", "af", "fold_to_bet")))
                          for key in live_ids if key in stats)
        cache_key = (live_ids, signature)
        if cache_key == self._opponent_cache_key and self._opponent_cache_value is not None:
            return self._opponent_cache_value
        rows = [stats[key] for key in live_ids if key in stats
                and int(stats[key].get("hands", 0)) >= 2]
        if not rows:
            result = (False, False, False, 0.0, 0.0)
            self._opponent_cache_key, self._opponent_cache_value = cache_key, result
            return result
        vpip = sum(float(x.get("vpip", 0.0)) for x in rows) / len(rows)
        pfr = sum(float(x.get("pfr", 0.0)) for x in rows) / len(rows)
        af = sum(float(x.get("af", 0.0)) for x in rows) / len(rows)
        fold = sum(float(x.get("fold_to_bet", 0.0)) for x in rows) / len(rows)
        station = vpip > 0.36 and pfr < 0.20 and af < 1.25
        nit = vpip < 0.19 and fold > 0.48
        maniac = vpip > 0.38 and af > 2.0
        tightness = max(0.0, min(1.0, (0.28 - vpip) * 2.2 + (pfr - 0.10) * 0.35))
        result = (station, nit, maniac, fold, tightness)
        self._opponent_cache_key, self._opponent_cache_value = cache_key, result
        return result

    def decide(self, observation: dict[str, Any]) -> dict[str, Any]:
        rng = observation.get("rng")
        if not isinstance(rng, random.Random):
            rng = random.Random(hash((tuple(observation.get("hole", ())),
                                      tuple(observation.get("board", ())),
                                      observation.get("seat", 0))))
        if self.load_noise and rng.random() < self.load_noise * 0.12:
            # Genetic load has one explicit misclick path. Its calls still use
            # the same price floor as deliberate and softmax-selected calls.
            allow_call = True
            if (float(observation["call_amount"]) > 1e-12
                    and (observation["street"] != "preflop"
                         or _postflop_call_is_terminal(observation))):
                equity = self._equity_for_call_observation(observation)
                odds = _postflop_pot_odds(observation)
                allow_call = equity >= _postflop_call_min_equity(
                    observation, odds, self._g("post_call_margin"))
            return self._noise_action(observation, rng,
                                      allow_call=allow_call)
        if observation["street"] == "preflop":
            preferred = self._preflop_action(observation, rng)
            allow_call = (None if float(observation["call_amount"]) > 1e-12
                          and _postflop_call_is_terminal(observation) else True)
        else:
            self._last_postflop_call_equity = None
            preferred = self._postflop_action(observation, rng)
            odds = _postflop_pot_odds(observation)
            equity = self._last_postflop_call_equity
            allow_call = (float(observation["call_amount"]) <= 1e-12
                          or (equity is not None
                              and equity >= _postflop_call_min_equity(
                                  observation, odds,
                                  self._g("post_call_margin"))))
        return self._softmax_mix(preferred, observation, rng,
                                 allow_call=allow_call)

    def _equity_for_call_observation(self, obs: dict[str, Any]) -> float:
        """Evaluate showdown equity for terminal calls and genetic-load misclicks."""
        equity_observation = obs
        if not obs.get("board"):
            committed_players = _committed_preflop_players(obs)
            if committed_players:
                stats = obs.get("opponent_stats", {})
                committed_stats = {
                    str(player_id): stats[str(player_id)]
                    for player in committed_players
                    if (player_id := player.get("id")) is not None
                    and str(player_id) in stats
                }
                equity_observation = dict(obs, players=committed_players,
                                         opponent_stats=committed_stats)
        _station, _nit, _maniac, _fold_rate, range_strength = self._read_opponents(
            equity_observation)
        range_strength *= self._g("ada_model_weight")
        hole = tuple(obs["hole"])
        board = tuple(obs["board"])
        if not board:
            return _cached_preflop_call_equity(
                _canonical_preflop_hole(hole),
                _committed_preflop_opponents(obs), range_strength)
        if _postflop_all_in_river_with_pending(obs):
            return self._expected_all_in_river_equity(obs, hole, board)
        return postflop_equity(
            hole, board,
            max(1, int(obs["active_opponents"])), range_strength,
            self._g("post_draw_respect"),
        )

    def _expected_all_in_river_equity(self, obs: dict[str, Any],
                                     hole: tuple[int, int],
                                     board: tuple[int, ...]) -> float:
        """Weight showdown equity by each pending player's fold/call case."""
        scenarios = _postflop_all_in_river_scenarios(
            obs, _postflop_call_amount(obs))
        if scenarios is None:
            _station, _nit, _maniac, _fold_rate, range_strength = self._read_opponents(obs)
            return postflop_equity(
                hole, board, max(1, int(obs["active_opponents"])),
                range_strength * self._g("ada_model_weight"),
                self._g("post_draw_respect"))
        expected_award = 0.0
        expected_eligible_pot = 0.0
        # Pending players' individual fold/call frequencies determine which
        # showdown cases occur. Keep the bettor's observed range fixed in both
        # cases so a loose caller cannot make a tight shove look weaker.
        bettor_range = (_range_strength_for_ids(
            obs, _postflop_all_in_river_bettor_ids(obs))
            * self._g("ada_model_weight"))
        for probability, eligible_pot, opponent_ids in scenarios:
            equity = postflop_equity(
                hole, board, max(1, len(opponent_ids)), bettor_range,
                self._g("post_draw_respect"))
            expected_award += probability * eligible_pot * equity
            expected_eligible_pot += probability * eligible_pot
        return expected_award / max(1e-12, expected_eligible_pot)

    def _preflop_action(self, obs: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        g = self._g
        hole = tuple(obs["hole"])
        strength = preflop_strength(hole)
        position = obs["position"]
        call_amount = float(obs["call_amount"])
        current_bet = float(obs["current_bet"])
        stack_total = float(obs["stack"] + obs["total_contribution"])
        history = [a for a in obs["action_history"] if a["street"] == "preflop"]
        raise_count = sum(a["action"] in {"bet", "raise", "all_in", "jam"} for a in history)
        limpers = sum(a["action"] == "call" for a in history)
        station, nit, maniac, fold_rate, _ = self._read_opponents(obs)
        model = g("ada_model_weight")
        vs_nit = model * g("ada_vs_nit") if nit else 0.0
        vs_maniac = model * g("ada_vs_maniac") if maniac else 0.0
        tilt = g("ada_tilt") * self._loss_pressure
        depth = g("ada_stack_depth")
        position_gene = g("ada_position")

        if raise_count == 0:
            if limpers:
                if stack_total <= 15.0:
                    jam_freq = 0.05 + 0.65 * g("pf_short_jam") * (0.75 + 0.25 * depth)
                    if strength >= _cutoff(jam_freq) and obs["can_raise"]:
                        return {"action": "all_in"}
                if position == "BB":
                    isolate_freq = 0.01 + 0.19 * g("pf_3bet_value")
                    if strength >= _cutoff(isolate_freq) and obs["can_raise"]:
                        size = 2.0 + 3.0 * g("pf_open_size") + limpers
                        return {"action": "raise", "raise_to": max(
                            float(obs["min_raise_to"]), size)}
                    return {"action": "check"}

                if position in {"BTN", "CO", "HJ"}:
                    isolate_freq = (0.05 + 0.75 * g("pf_open_late"))
                    isolate_freq *= 1.0 + 0.30 * position_gene
                elif position == "SB":
                    isolate_freq = 0.05 + 0.75 * g("pf_open_sb")
                    isolate_freq *= 1.0 - 0.28 * position_gene
                else:
                    isolate_freq = 0.03 + 0.48 * g("pf_open_early")
                    isolate_freq *= 1.0 - 0.28 * position_gene
                isolate_freq /= 1.0 + 0.10 * max(0, limpers - 1)
                isolate_freq = max(0.01, min(0.90, isolate_freq))
                if strength >= _cutoff(isolate_freq):
                    if obs["can_raise"]:
                        size = 2.0 + 3.0 * g("pf_open_size")
                        if stack_total <= 25.0:
                            size *= 1.0 - 0.28 * depth
                        size += limpers
                        return {"action": "raise", "raise_to": max(
                            float(obs["min_raise_to"]), size)}
                    call_limit = max(0.0, float(obs["call_amount"]))
                    return {"action": "call"} if call_limit > 1e-12 else {"action": "check"}

                call_limit = max(0.0, float(obs["call_amount"]))
                overlimp_gene = (g("pf_bb_defend") if position == "SB"
                                 else g("pf_call_vs_raise"))
                overlimp_freq = (0.05 + 0.85 * g("pf_bb_defend")
                                 if position == "SB"
                                 else 0.04 + 0.48 * g("pf_call_vs_raise"))
                if (_is_speculative_overlimp(hole)
                        and overlimp_gene >= 0.15
                        and 1e-12 < call_limit <= 2.0):
                    return {"action": "call"}
                if strength >= _cutoff(overlimp_freq) and call_limit > 1e-12:
                    return {"action": "call"}
                return {"action": "fold" if call_limit > 1e-12 else "check"}

            if position == "BB" and call_amount <= 1e-12:
                return {"action": "check"}
            if position in {"BTN", "CO", "HJ"} or position.startswith("UTG") or position == "MP":
                freq = 0.03 + 0.57 * g("pf_open_early")
                if position in {"BTN", "CO", "HJ"}:
                    freq = 0.05 + 0.95 * g("pf_open_late")
            elif position == "SB":
                freq = 0.05 + 0.95 * g("pf_open_sb")
            else:
                freq = 0.03 + 0.57 * g("pf_open_early")
            if position in {"BTN", "CO", "HJ"}:
                freq *= 1.0 + 0.30 * position_gene
            elif position.startswith("UTG") or position in {"MP", "SB"}:
                freq *= 1.0 - 0.28 * position_gene
            if nit:
                freq += 0.12 * vs_nit * fold_rate
            if station:
                freq -= 0.025 * model * g("ada_vs_station")
            if stack_total <= 15.0:
                jam_freq = 0.05 + 0.65 * g("pf_short_jam") * (0.75 + 0.25 * depth)
                if strength >= _cutoff(jam_freq):
                    return {"action": "all_in"}
            if tilt:
                freq += 0.12 * tilt
            freq = max(0.01, min(1.0, freq))
            if strength >= _cutoff(freq):
                if (g("pf_limp") > 0.0 and rng.random() < 0.8 * g("pf_limp")
                        and call_amount > 0):
                    return {"action": "call"}
                size = 2.0 + 3.0 * g("pf_open_size")
                if stack_total <= 25.0:
                    size *= 1.0 - 0.28 * depth
                if call_amount <= 1e-12 and not obs["can_raise"]:
                    return {"action": "check"}
                return {"action": "raise", "raise_to": max(float(obs["min_raise_to"]), size)}
            if position == "SB" and call_amount > 0 and strength >= _cutoff(0.05 + 0.85 * g("pf_bb_defend")):
                return {"action": "call"}
            return {"action": "fold" if call_amount > 0 else "check"}

        # A 4-bet/jam gene controls decisions facing two or more raises, even
        # at short stack depth. In particular its zero endpoint is AA only.
        if raise_count >= 2:
            jam_freq = 0.0046 + 0.1454 * g("pf_4bet_jam")
            if ((g("pf_4bet_jam") <= 1e-12 and preflop_class(hole) == "AA") or
                    (g("pf_4bet_jam") > 1e-12 and strength >= _cutoff(jam_freq))) and obs["can_raise"]:
                return {"action": "all_in"}

        # Short stacks use a push/fold range against at most one raise. Against
        # a 3-bet or later raise, defer to the 4-bet gene and priced call logic.
        if stack_total <= 15.0 and raise_count == 1:
            jam_freq = 0.05 + 0.65 * g("pf_short_jam") * (0.75 + 0.25 * depth)
            if strength >= _cutoff(jam_freq) and obs["can_raise"]:
                return {"action": "all_in"}
        bb = position == "BB"
        call_freq = (0.05 + 0.85 * g("pf_bb_defend")) if bb and raise_count == 1 else (0.02 + 0.48 * g("pf_call_vs_raise"))
        # Price matters independently of the hand-range gene: expensive calls
        # need a stronger hand, including in 3-bet and 4-bet pots.
        pot_odds = float(obs.get("pot_odds", call_amount / max(1e-12, float(obs.get("pot", 0.0)) + call_amount)))
        price_fraction = call_amount / max(1e-12, stack_total)
        call_freq *= max(0.02, min(1.0, 1.0 - 0.90 * pot_odds - 0.70 * price_fraction))
        if stack_total < 35.0:
            call_freq *= 1.0 - 0.35 * depth
        if tilt:
            call_freq += tilt * 0.10
        call_freq = max(0.01, min(0.95, call_freq))
        value_freq = 0.01 + 0.19 * g("pf_3bet_value")
        if raise_count == 1 and strength >= _cutoff(value_freq) and obs["can_raise"]:
            multiplier = 2.5 + 2.5 * g("pf_3bet_size")
            target = current_bet * multiplier
            return {"action": "raise", "raise_to": max(float(obs["min_raise_to"]), target)}
        call_cutoff = _cutoff(call_freq)
        bluff_band = 0.12 * g("pf_3bet_bluff")
        bluff_prob = 0.60 * g("pf_3bet_bluff")
        if (raise_count == 1 and strength < call_cutoff and
                strength >= call_cutoff - bluff_band and obs["can_raise"] and rng.random() < bluff_prob):
            target = current_bet * (2.5 + 2.5 * g("pf_3bet_size"))
            return {"action": "raise", "raise_to": max(float(obs["min_raise_to"]), target)}
        if strength >= call_cutoff:
            return {"action": "call"}
        return {"action": "fold"}

    def _postflop_action(self, obs: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        g = self._g
        hole = tuple(obs["hole"])
        board = tuple(obs["board"])
        street = obs["street"]
        call_amount = float(obs["call_amount"])
        pot = max(0.0, float(obs["pot"]))
        active = max(1, int(obs["active_opponents"]))
        station, nit, maniac, fold_rate, range_strength = self._read_opponents(obs)
        model = g("ada_model_weight")
        range_strength *= model
        vs_station = model * g("ada_vs_station") if station else 0.0
        vs_nit = model * g("ada_vs_nit") if nit else 0.0
        vs_maniac = model * g("ada_vs_maniac") if maniac else 0.0
        draw_respect = g("post_draw_respect")
        if _postflop_all_in_river_with_pending(obs):
            equity = self._expected_all_in_river_equity(obs, hole, board)
        else:
            equity = postflop_equity(hole, board, active, range_strength, draw_respect)
        self._last_postflop_call_equity = equity
        has_draw = _is_draw(hole, board)
        history = [a for a in obs["action_history"] if a["street"] == street]
        preflop_aggressor = obs.get("preflop_aggressor_id")
        hero_id = obs["seat_id"]
        in_position = _postflop_in_position(obs)
        checkraised = any(a["seat_id"] == hero_id and a["action"] == "check" for a in history[:-1])
        facing_cbet = _facing_cbet(obs, history, preflop_aggressor, hero_id)
        threshold = 0.40 + 0.50 * g("post_value_threshold")
        if station:
            threshold -= 0.12 * vs_station
        call_margin = -0.15 + 0.40 * g("post_call_margin")
        raise_threshold = 0.55 + 0.40 * g("post_raise_threshold")
        if maniac:
            call_margin -= 0.12 * vs_maniac
            raise_threshold += 0.025 * vs_maniac
        if nit:
            call_margin += 0.035 * vs_nit
        if g("ada_tilt") * self._loss_pressure:
            call_margin -= 0.08 * g("ada_tilt") * self._loss_pressure
        if active > 1:
            threshold += 0.025 * (active - 1)
        if in_position:
            threshold -= 0.035 * g("ada_position")
            call_margin -= 0.025 * g("ada_position")
        else:
            threshold += 0.045 * g("ada_position")
            call_margin += 0.035 * g("ada_position")

        spr = _postflop_spr(obs, pot, call_amount)
        if has_draw and street != "river":
            # Implied odds: equity from runouts already counts the draw itself; this gene sets
            # how much future winnings justify calling below raw pot odds. Only
            # stacks still available after the call can pay those future winnings.
            implied_spr = _post_call_effective_spr(obs, pot, call_amount)
            call_margin -= 0.08 * draw_respect * min(1.0, implied_spr / 4.0)
        commit_gene = g("post_commit_spr")
        commit_spr = 0.5 + 3.5 * commit_gene
        commit_equity = 0.70 - 0.20 * commit_gene
        should_commit = spr < commit_spr and equity >= commit_equity

        if call_amount > 1e-12:
            actual_call_amount = _postflop_call_amount(obs)
            odds = _postflop_pot_odds(obs)
            terminal_call = _postflop_call_is_terminal(obs)
            unmatchable_raise = (terminal_call
                                 and _postflop_raise_is_unmatchable_call(obs))
            minimum_call_equity = _postflop_call_min_equity(
                obs, odds, g("post_call_margin"))
            size_pressure = actual_call_amount / max(1.0, pot)
            pressure = g("agg_fold_to_pressure") * min(0.30, max(0.0, size_pressure - 0.35) * 0.12)
            effective_margin = call_margin + pressure
            if should_commit:
                if terminal_call:
                    if equity >= minimum_call_equity:
                        if obs["can_raise"] and not unmatchable_raise:
                            return {"action": "all_in"}
                        return {"action": "call"}
                else:
                    return {"action": "all_in"} if obs["can_raise"] else {"action": "call"}
            call_threshold = _postflop_call_threshold(odds, effective_margin)
            if terminal_call:
                call_threshold = max(call_threshold, minimum_call_equity)
            if equity >= raise_threshold and obs["can_raise"]:
                if unmatchable_raise:
                    if equity >= minimum_call_equity:
                        return {"action": "call"}
                else:
                    return self._raise_action(obs, pot, polar=True)
            if has_draw and g("agg_semibluff") > 0.0 and obs["can_raise"] and rng.random() < g("agg_semibluff"):
                if unmatchable_raise:
                    if equity >= minimum_call_equity:
                        return {"action": "call"}
                else:
                    return self._raise_action(obs, pot, polar=True)
            if equity >= call_threshold:
                if (checkraised and not in_position and rng.random() < 0.4 * g("agg_check_raise") and obs["can_raise"]):
                    if not unmatchable_raise:
                        return self._raise_action(obs, pot, polar=True)
                return {"action": "call"}
            hero_stack = float(obs["stack"])
            pot_before_bet = max(0.0, pot - call_amount)
            moderate_float_size = (call_amount <= hero_stack / 3.0
                                   and call_amount <= max(1.0, pot_before_bet))
            if (equity >= minimum_call_equity
                    and facing_cbet and in_position and moderate_float_size
                    and rng.random() < 0.60 * g("agg_float")):
                return {"action": "call"}
            return {"action": "fold"}

        # No bet to face. Checking is always the fallback.
        if should_commit and obs["can_raise"]:
            return {"action": "all_in"}
        slowplay = equity >= min(0.99, threshold + 0.20) and rng.random() < 0.70 * g("post_slowplay")
        if slowplay:
            return {"action": "check"}
        is_preflop_aggressor = preflop_aggressor == hero_id
        has_flop_cbet = any(
            action["street"] == "flop" and action["seat_id"] == hero_id
            and action["action"] in {"bet", "raise", "all_in", "jam"}
            for action in obs["action_history"]
        )
        if street == "flop" and is_preflop_aggressor and rng.random() < g("agg_cbet_flop"):
            return self._bet_action(obs, pot, polar=equity >= raise_threshold or equity < 0.30)
        if street == "turn" and has_flop_cbet and equity < threshold and rng.random() < 0.90 * g("agg_barrel_turn"):
            return self._bet_action(obs, pot, polar=True)
        if street == "river" and equity < 0.38 and rng.random() < 0.60 * g("agg_river_bluff"):
            return self._bet_action(obs, pot, polar=True)
        if has_draw and equity < threshold and rng.random() < g("agg_semibluff"):
            return self._bet_action(obs, pot, polar=True)
        if street == "flop" and not is_preflop_aggressor and preflop_aggressor is not None:
            if rng.random() < 0.50 * g("agg_donk"):
                return self._bet_action(obs, pot, polar=equity >= raise_threshold)
        value_threshold = threshold
        if station:
            value_threshold -= 0.10 * vs_station
        if equity >= value_threshold:
            return self._bet_action(obs, pot, polar=equity >= raise_threshold)
        return {"action": "check"}

    def _bet_action(self, obs: dict[str, Any], pot: float, polar: bool) -> dict[str, Any]:
        g = self._g
        fraction = (0.50 + 1.50 * g("post_polar_size")) if polar else (0.25 + 1.00 * g("post_bet_size"))
        fraction *= self._stack_size_factor(obs)
        amount = max(1.0, pot * fraction)
        target = float(obs["round_contribution"]) + amount
        target = min(float(obs["max_raise_to"]), max(float(obs["min_raise_to"]), target))
        if not obs["can_raise"]:
            return {"action": "check"}
        return {"action": "bet", "raise_to": target}

    def _raise_action(self, obs: dict[str, Any], pot: float, polar: bool) -> dict[str, Any]:
        g = self._g
        fraction = (0.50 + 1.50 * g("post_polar_size")) if polar else (0.25 + g("post_bet_size"))
        fraction *= self._stack_size_factor(obs)
        last = max(float(obs["last_bet_size"]), float(obs["min_raise_size"]))
        target = float(obs["current_bet"]) + max(2.0 * last, pot * fraction)
        target = min(float(obs["max_raise_to"]), max(float(obs["min_raise_to"]), target))
        if not obs["can_raise"]:
            return {"action": "call"}
        return {"action": "raise", "raise_to": target}

    def _stack_size_factor(self, obs: dict[str, Any]) -> float:
        own = float(obs["stack"] + obs["total_contribution"])
        opponent_stacks = [float(player["stack"] + player["contribution"])
                           for player in obs["players"]
                           if player["in_hand"] and player["id"] != obs["seat_id"]]
        effective = min([own, *opponent_stacks]) if opponent_stacks else own
        shallow = max(0.0, min(1.0, (40.0 - effective) / 40.0))
        return 1.0 + 0.35 * self._g("ada_stack_depth") * shallow

    def _softmax_mix(self, preferred: dict[str, Any], obs: dict[str, Any],
                     rng: random.Random, allow_call: bool | None = True) -> dict[str, Any]:
        call_amount = float(obs["call_amount"])
        terminal_call = call_amount > 1e-12 and _postflop_call_is_terminal(obs)
        unmatchable_raise = (terminal_call
                             and _postflop_raise_is_unmatchable_call(obs))
        preferred_action = preferred.get("action")
        unmatchable_actions = {"bet", "raise", "all_in", "jam"}

        def call_is_allowed() -> bool:
            nonlocal allow_call
            if allow_call is None:
                equity = self._equity_for_call_observation(obs)
                odds = _postflop_pot_odds(obs)
                allow_call = equity >= _postflop_call_min_equity(
                    obs, odds, self._g("post_call_margin"))
            return allow_call

        if (call_amount > 1e-12 and preferred_action == "call"
                and not call_is_allowed()):
            preferred = {"action": "fold"}
        elif unmatchable_raise and preferred_action in unmatchable_actions:
            preferred = {"action": "call" if call_is_allowed() else "fold"}
        temperature = 0.025 + 0.68 * self._g("ada_mix_temperature") + 0.08 * self.load_noise
        if temperature < 0.055 or rng.random() > min(0.92, temperature * 0.72):
            return preferred
        alternatives: list[tuple[dict[str, Any], float]] = [(preferred, 2.2)]
        if call_amount > 1e-12:
            if call_is_allowed():
                alternatives.append(({"action": "call"}, 1.25))
            alternatives.append(({"action": "fold"}, 0.15 + self._g("agg_fold_to_pressure")))
        else:
            alternatives.append(({"action": "check"}, 1.20))
        if obs["can_raise"] and not unmatchable_raise:
            alternatives.append((self._raise_action(obs, float(obs["pot"]), polar=True), 0.55))
        maximum = max(score for _, score in alternatives)
        weights = [math.exp((score - maximum) / max(temperature, 0.025)) for _, score in alternatives]
        pick = rng.random() * sum(weights)
        for (action, _), weight in zip(alternatives, weights):
            pick -= weight
            if pick <= 0.0:
                return action
        return alternatives[0][0]

    @staticmethod
    def _noise_action(obs: dict[str, Any], rng: random.Random,
                      allow_call: bool = True) -> dict[str, Any]:
        choices = [{"action": "check"}]
        call_amount = float(obs["call_amount"])
        terminal_call = call_amount > 1e-12 and _postflop_call_is_terminal(obs)
        unmatchable_raise = (terminal_call
                             and _postflop_raise_is_unmatchable_call(obs))
        if call_amount > 0:
            # Replace a prohibited noisy call with a fold. Keeping both fold
            # entries preserves the old all-in probability when a raise is
            # also available.
            choices = [{"action": "call" if allow_call else "fold"}]
            choices.append({"action": "fold"})
        if obs["can_raise"]:
            if unmatchable_raise:
                choices.append({"action": "call" if allow_call else "fold"})
            else:
                choices.append({"action": "all_in"})
        return rng.choice(choices)

