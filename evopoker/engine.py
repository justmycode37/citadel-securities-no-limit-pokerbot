"""No-Limit Hold'em hand engine used by the arena and command-line tools."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from .cards import shuffled_deck
from .evaluator import _evaluate_code

BIG_BLIND = 1.0
SMALL_BLIND = 0.5


def _position_names(table_size: int, button: int) -> list[str]:
    names = ["BTN"] * table_size
    if table_size == 2:
        names[button] = "SB"
        names[(button + 1) % table_size] = "BB"
        return names
    labels_by_size = {
        3: ["BTN", "SB", "BB"],
        4: ["BTN", "SB", "BB", "UTG"],
        5: ["BTN", "SB", "BB", "UTG", "CO"],
        6: ["BTN", "SB", "BB", "UTG", "HJ", "CO"],
        7: ["BTN", "SB", "BB", "UTG", "MP", "HJ", "CO"],
        8: ["BTN", "SB", "BB", "UTG", "UTG+1", "MP", "HJ", "CO"],
        9: ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "HJ", "CO"],
    }
    labels = labels_by_size[table_size]
    for offset, label in enumerate(labels):
        names[(button + offset) % table_size] = label
    return names


def _action_parts(action: Any) -> tuple[str, float | None]:
    if isinstance(action, str):
        return action.lower(), None
    if not isinstance(action, Mapping):
        return "fold", None
    kind = str(action.get("action", action.get("type", "fold"))).lower()
    amount = action.get("raise_to", action.get("amount"))
    try:
        amount = None if amount is None else float(amount)
    except (TypeError, ValueError):
        amount = None
    if amount is not None and not math.isfinite(amount):
        return "invalid", None
    return kind, amount


def _call_policy(policy: Any, observation: dict[str, Any]) -> Any:
    if hasattr(policy, "decide"):
        return policy.decide(observation)
    if callable(policy):
        return policy(observation)
    raise TypeError("a seat policy must have decide(observation) or be callable")


def _pay(stacks: list[float], round_contrib: list[float], total_contrib: list[float],
         seat: int, amount: float) -> float:
    amount = max(0.0, min(amount, stacks[seat]))
    stacks[seat] -= amount
    round_contrib[seat] += amount
    total_contrib[seat] += amount
    return amount


def _pot_awards(contributions: list[float], eligible: list[bool], holes: list[tuple[int, int]],
                board: list[int]) -> list[float]:
    awards = [0.0] * len(contributions)
    levels = sorted({amount for amount in contributions if amount > 1e-12})
    previous = 0.0
    ranks: dict[int, int] = {}
    if len(board) == 5:
        for i, can_win in enumerate(eligible):
            if can_win:
                ranks[i] = _evaluate_code(holes[i] + tuple(board))
    for level in levels:
        contributors = [i for i, amount in enumerate(contributions) if amount + 1e-12 >= level]
        pot = (level - previous) * len(contributors)
        winners = [i for i in contributors if eligible[i]]
        if winners:
            if len(winners) == 1 or len(board) != 5:
                best = winners[0]
                winners = [best]
            else:
                best_rank = max(ranks[i] for i in winners)
                winners = [i for i in winners if ranks[i] == best_rank]
            share = pot / len(winners)
            for winner in winners:
                awards[winner] += share
        previous = level
    return awards


def play_hand(policies: Sequence[Any], seat_ids: Sequence[str] | None = None,
              stack_bb: float = 100.0, ante_bb: float = 0.0, button: int = 0,
              seed: int = 0, details: bool = False):
    """Play one hand and return per-seat net chips and hand statistics.

    Policy observations contain the acting seat's cards and public information
    only.  ``seed`` controls the deck and all policy randomness via the public
    observation's private RNG handle.
    """
    n = len(policies)
    if not 2 <= n <= 9:
        raise ValueError("table size must be between 2 and 9")
    if seat_ids is None:
        seat_ids = [str(i) for i in range(n)]
    if len(seat_ids) != n:
        raise ValueError("seat_ids length must match policies")
    if not 0 <= button < n:
        raise ValueError("button outside table")
    if stack_bb <= 0.0 or ante_bb < 0.0:
        raise ValueError("stack_bb must be positive and ante_bb non-negative")

    deck = shuffled_deck(seed)
    cursor = 0
    hole_cards: list[list[int]] = [[] for _ in range(n)]
    for card_round in range(2):
        for seat in range(n):
            hole_cards[seat].append(deck[cursor])
            cursor += 1
    holes: list[tuple[int, int]] = [tuple(cards) for cards in hole_cards]  # type: ignore[list-item]

    stacks = [float(stack_bb)] * n
    total_contrib = [0.0] * n
    round_contrib = [0.0] * n
    folded = [False] * n
    stats: list[dict[str, float | int]] = [
        {"vpip_hands": 0, "pfr_hands": 0, "bets": 0, "raises": 0, "calls": 0,
         "folds_to_bet": 0, "faced_bet": 0, "saw_flop": 0, "showdowns": 0,
         "showdown_wins": 0, "bb_won_showdown": 0.0,
         "open_limp_hands": 0, "overlimp_hands": 0}
        for _ in range(n)
    ]
    positions = _position_names(n, button)
    sb = (button + 1) % n if n > 2 else button
    bb = (button + 2) % n if n > 2 else (button + 1) % n
    for seat in range(n):
        ante = min(ante_bb, stacks[seat])
        stacks[seat] -= ante
        total_contrib[seat] += ante
    _pay(stacks, round_contrib, total_contrib, sb, SMALL_BLIND)
    _pay(stacks, round_contrib, total_contrib, bb, BIG_BLIND)
    current_bet = max(round_contrib)
    min_raise_size = BIG_BLIND
    board: list[int] = []
    preflop_aggressor: int | None = None
    last_aggressor: int | None = None
    last_bet_size = BIG_BLIND
    action_history: list[dict[str, Any]] = []
    preflop_call_count = 0
    preflop_aggression_seen = False
    # One deterministic stream per seat avoids hashing/seeding a new Random
    # for every action while keeping one player's random draws independent of
    # how often another policy samples.
    action_rngs = [random.Random(f"evopoker-action-v2:{seed}:{i}:{seat_ids[i]}") for i in range(n)]

    def active_seats() -> list[int]:
        return [i for i in range(n) if not folded[i]]

    def action_order(first: int) -> list[int]:
        return [(first + k) % n for k in range(n)]

    def betting_round(street: str, order: list[int]) -> None:
        nonlocal current_bet, min_raise_size, preflop_aggressor, last_aggressor, last_bet_size
        nonlocal preflop_call_count, preflop_aggression_seen
        pending = [i for i in order if not folded[i] and stacks[i] > 1e-12]
        raise_rights = [True] * n
        while pending and len(active_seats()) > 1:
            seat = pending.pop(0)
            if folded[seat] or stacks[seat] <= 1e-12:
                continue
            call_amount = max(0.0, current_bet - round_contrib[seat])
            can_raise = raise_rights[seat] and stacks[seat] > call_amount + 1e-12 and any(
                other != seat and not folded[other] and stacks[other] > 1e-12
                for other in range(n)
            )
            max_raise_to = round_contrib[seat] + stacks[seat]
            min_raise_to = current_bet + min_raise_size
            public_players = [
                {"id": seat_ids[i], "position": positions[i], "stack": stacks[i],
                 "in_hand": not folded[i], "all_in": stacks[i] <= 1e-12,
                 "contribution": total_contrib[i], "round_contribution": round_contrib[i]}
                for i in range(n)
            ]
            observation = {
                "seat": seat, "seat_id": seat_ids[seat], "table_size": n,
                "position": positions[seat], "street": street,
                "hole": holes[seat], "board": tuple(board),
                "pot": sum(total_contrib), "call_amount": call_amount,
                "pot_odds": call_amount / max(1e-12, sum(total_contrib) + call_amount),
                "stack": stacks[seat], "stack_start": stack_bb,
                "round_contribution": round_contrib[seat],
                "total_contribution": total_contrib[seat],
                "current_bet": current_bet, "min_raise_to": min_raise_to,
                "max_raise_to": max_raise_to, "min_raise_size": min_raise_size,
                "can_raise": can_raise, "players": public_players,
                "active_opponents": sum(1 for i in range(n) if i != seat and not folded[i]),
                "players_to_act": sum(1 for i in pending
                                      if not folded[i] and stacks[i] > 1e-12),
                "opponents_with_chips": sum(1 for i in range(n) if i != seat and not folded[i] and stacks[i] > 0),
                "preflop_aggressor_id": None if preflop_aggressor is None else seat_ids[preflop_aggressor],
                "last_aggressor_id": None if last_aggressor is None else seat_ids[last_aggressor],
                "last_bet_size": last_bet_size,
                "action_history": tuple(action_history),
                "opponent_stats": getattr(policies[seat], "opponent_stats", {}),
                "rng": action_rngs[seat],
            }
            action, amount = _action_parts(_call_policy(policies[seat], observation))
            if action == "invalid":
                action = "call" if call_amount > 0 else "check"
            elif action not in {"fold", "check", "call", "bet", "raise", "all_in", "jam"}:
                action = "fold" if call_amount > 0 else "check"
            old_bet = current_bet
            paid = 0.0
            if call_amount > 1e-12:
                # Count one wager-facing decision, regardless of whether it
                # ends in a fold, call, or raise.
                stats[seat]["faced_bet"] += 1
            if action == "fold" and call_amount > 1e-12:
                folded[seat] = True
                stats[seat]["folds_to_bet"] += 1
            elif action == "fold":
                # Folding for free is a policy error; checking is always legal.
                action = "check"
            elif action == "check":
                if call_amount > 1e-12:
                    action = "call"
                    paid = _pay(stacks, round_contrib, total_contrib, seat, call_amount)
                    stats[seat]["calls"] += 1
            elif action == "call":
                paid = _pay(stacks, round_contrib, total_contrib, seat, call_amount)
                if call_amount > 1e-12:
                    stats[seat]["calls"] += 1
            elif action in {"bet", "raise", "all_in", "jam"}:
                if not can_raise:
                    paid = _pay(stacks, round_contrib, total_contrib, seat, call_amount)
                    if call_amount > 1e-12:
                        stats[seat]["calls"] += 1
                    action = "call" if call_amount > 0 else "check"
                else:
                    max_to = max_raise_to
                    target = max_to if action in {"all_in", "jam"} else amount
                    if target is None:
                        target = min_raise_to
                    target = min(float(target), max_to)
                    if target <= current_bet + 1e-12:
                        paid = _pay(stacks, round_contrib, total_contrib, seat, call_amount)
                        if call_amount > 1e-12:
                            stats[seat]["calls"] += 1
                        action = "call" if call_amount > 0 else "check"
                    else:
                        is_all_in = target >= max_to - 1e-12
                        if target + 1e-12 < min_raise_to and not is_all_in:
                            # Illegal undersized raise: downgrade to a call.
                            paid = _pay(stacks, round_contrib, total_contrib, seat, call_amount)
                            if call_amount > 1e-12:
                                stats[seat]["calls"] += 1
                            action = "call" if call_amount > 0 else "check"
                        else:
                            paid = _pay(stacks, round_contrib, total_contrib, seat,
                                        target - round_contrib[seat])
                            raise_size = target - old_bet
                            full_raise = raise_size + 1e-12 >= min_raise_size
                            current_bet = target
                            last_bet_size = raise_size
                            stats[seat]["raises" if old_bet > 1e-12 else "bets"] += 1
                            if street == "preflop":
                                preflop_aggressor = seat
                            last_aggressor = seat
                            raise_rights[seat] = False
                            if full_raise:
                                min_raise_size = raise_size
                                # A full raise reopens action for every live
                                # player; a short all-in only makes owing
                                # players act again and preserves their prior
                                # raise-right state.
                                for other in range(n):
                                    if other != seat and not folded[other]:
                                        raise_rights[other] = True
                            tail = action_order((seat + 1) % n)
                            pending = [i for i in tail if i != seat and not folded[i]
                                       and stacks[i] > 1e-12
                                       and round_contrib[i] + 1e-12 < current_bet]
                            # Players who have not yet acted still need their
                            # turn even if they currently owe no additional
                            # chips (for example, the big blind's option).
                            if full_raise:
                                acted = {int(a["seat"]) for a in action_history
                                         if a["street"] == street and "seat" in a}
                                pending.extend(i for i in tail if i != seat and not folded[i]
                                               and stacks[i] > 1e-12 and i not in acted
                                               and i not in pending)
            raise_rights[seat] = False
            preflop_call_type = None
            if street == "preflop" and action == "call" and paid > 1e-12:
                if not preflop_aggression_seen:
                    preflop_call_type = "overlimp" if preflop_call_count else "open_limp"
                    stats[seat][f"{preflop_call_type}_hands"] = 1
                preflop_call_count += 1
            elif street == "preflop" and action in {"bet", "raise", "all_in", "jam"}:
                preflop_aggression_seen = True
            if street == "preflop" and paid > 1e-12:
                # Forced blinds do not count; voluntary preflop action does.
                stats[seat]["vpip_hands"] = 1
            if street == "preflop" and action in {"bet", "raise", "all_in", "jam"}:
                stats[seat]["pfr_hands"] = 1
            trace = {"seat": seat, "seat_id": seat_ids[seat], "position": positions[seat],
                     "street": street, "action": action, "paid": paid,
                     "current_bet": current_bet}
            if preflop_call_type is not None:
                trace["preflop_call_type"] = preflop_call_type
            action_history.append(trace)
            if len(active_seats()) <= 1:
                break

    first_preflop = (bb + 1) % n
    betting_round("preflop", action_order(first_preflop))
    if len(active_seats()) > 1:
        for seat in active_seats():
            stats[seat]["saw_flop"] = 1
        # Burn one, then deal flop.
        cursor += 1
        board.extend(deck[cursor:cursor + 3])
        cursor += 3
        for street in ("flop", "turn", "river"):
            if street != "flop":
                cursor += 1
                board.append(deck[cursor])
                cursor += 1
            round_contrib = [0.0] * n
            current_bet = 0.0
            min_raise_size = BIG_BLIND
            if len(active_seats()) > 1 and any(stacks[i] > 1e-12 for i in active_seats()):
                betting_round(street, action_order((button + 1) % n))
            if len(active_seats()) <= 1:
                break
        if len(active_seats()) > 1 and len(board) == 5:
            for seat in active_seats():
                stats[seat]["showdowns"] = 1
    if len(active_seats()) == 1:
        winner = active_seats()[0]
        awards = [0.0] * n
        awards[winner] = sum(total_contrib)
    else:
        awards = _pot_awards(total_contrib, [not x for x in folded], holes, board)
        if len(board) == 5:
            best = max(_evaluate_code(holes[i] + tuple(board)) for i in active_seats())
            for i in active_seats():
                if _evaluate_code(holes[i] + tuple(board)) == best:
                    stats[i]["showdown_wins"] = 1
                    stats[i]["bb_won_showdown"] += awards[i]
    for i in range(n):
        stacks[i] += awards[i]
    net = [stacks[i] - stack_bb for i in range(n)]
    for i in range(n):
        faced = int(stats[i]["faced_bet"])
        calls = int(stats[i]["calls"])
        aggression = int(stats[i]["bets"]) + int(stats[i]["raises"])
        showdowns = int(stats[i]["showdowns"])
        saw_flop = int(stats[i]["saw_flop"])
        stats[i].update({
            "vpip": float(stats[i]["vpip_hands"]),
            "pfr": float(stats[i]["pfr_hands"]),
            "open_limp": float(stats[i]["open_limp_hands"]),
            "overlimp": float(stats[i]["overlimp_hands"]),
            "af": aggression / max(1, calls),
            "wtsd": showdowns / max(1, saw_flop),
            "wsd": float(stats[i]["showdown_wins"]) / max(1, showdowns),
            "fold_to_bet": int(stats[i]["folds_to_bet"]) / max(1, faced),
            "hands": 1,
        })
    if abs(sum(net)) > 1e-7:
        raise AssertionError(f"chip conservation violated: net sum={sum(net)!r}")
    if details:
        return net, stats, {
            "holes": holes, "board": tuple(board), "positions": positions,
            "actions": action_history, "contributions": total_contrib,
            "awards": awards, "button": button,
        }
    return net, stats

