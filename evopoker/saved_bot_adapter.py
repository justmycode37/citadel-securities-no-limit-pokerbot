"""In-process adapter for the repository's independent saved pokerbot."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from .cards import card_text

CHIP_SCALE = 100


@lru_cache(maxsize=1)
def _saved_decider():
    # Loading/checksum validation is intentionally done once per process, not
    # once per hand or policy decision.
    from pokerbot.saved_bot import load_bot
    return load_bot()


def _chips(value: float) -> int:
    return max(0, int(round(float(value) * CHIP_SCALE)))


def _protocol_position(value: Any) -> Any:
    return {"HJ": "MP", "UTG+1": "MP", "UTG+2": "MP"}.get(value, value)


def _contestable_pot(observation: dict[str, Any]) -> float:
    players = observation.get("players", ())
    hero_id = observation.get("seat_id")
    hero = next((player for player in players if player.get("id") == hero_id), None)
    if hero is None or not hero.get("in_hand"):
        return 0.0
    call_amount = min(
        max(0.0, float(observation.get("call_amount", 0.0))),
        max(0.0, float(hero.get("stack", 0.0))),
    )
    hero_limit = float(hero.get("contribution", 0.0)) + call_amount
    contributions = [max(0.0, float(player.get("contribution", 0.0)))
                     for player in players]
    opponent_limits = [float(player.get("contribution", 0.0))
                       + float(player.get("stack", 0.0))
                       for player in players
                       if player.get("id") != hero_id and player.get("in_hand")]
    if not opponent_limits:
        return 0.0
    total = 0.0
    previous = 0.0
    boundaries = set(contributions)
    boundaries.add(hero_limit)
    boundaries.update(opponent_limits)
    for level in sorted(value for value in boundaries if value > 0.0):
        if level <= previous:
            continue
        layer = (level - previous) * sum(value >= level for value in contributions)
        if hero_limit >= level and any(limit >= level for limit in opponent_limits):
            total += layer
        previous = level
    return min(total, float(observation.get("pot", 0.0)))


def translate_observation(observation: dict[str, Any]) -> dict[str, Any]:
    """Map evopoker's public state to the saved bot's validated JSON protocol."""
    table_size = int(observation["table_size"])
    if table_size > 8:
        raise ValueError("saved bot adapter supports at most 8 table seats")
    position = _protocol_position(str(observation["position"]))
    current_bet_chips = _chips(float(observation["round_contribution"]))
    stack_chips = max(1, _chips(float(observation["stack"])))
    raw_call_amount = max(0.0, float(observation["call_amount"]))
    call_chips = (min(stack_chips, max(1, _chips(raw_call_amount)))
                  if raw_call_amount > 1e-12 else 0)
    current_table_chips = current_bet_chips + call_chips
    max_raise_chips = current_bet_chips + stack_chips
    min_raise_chips = max(
        math.ceil(float(observation["min_raise_to"]) * CHIP_SCALE - 1e-12),
        current_table_chips + 1,
    )
    legal_actions = ["fold", "call"] if call_chips > 0 else ["check"]
    if (observation.get("can_raise")
            and max_raise_chips > current_table_chips):
        # The external protocol represents a legal short all-in as a single
        # raise target; evopoker accepts it when the engine maximum is below
        # its ordinary minimum raise.
        if min_raise_chips > max_raise_chips:
            min_raise_chips = max_raise_chips
        legal_actions.append("raise")

    players = observation.get("players", ())
    history = [{
        "street": action["street"],
        "player": action.get("seat_id", action.get("seat")),
        "action": action["action"],
        "amount": _chips(action.get("current_bet", 0.0)),
        "added": _chips(action.get("paid", 0.0)),
        "position": _protocol_position(action.get("position")),
    } for action in observation.get("action_history", ())]
    return {
        "hole_cards": [card_text(card) for card in observation["hole"]],
        "board": [card_text(card) for card in observation["board"]],
        "pot": _chips(observation["pot"]),
        "to_call": call_chips,
        "stack": stack_chips,
        # The protocol defines current_bet as hero's street contribution.
        "current_bet": current_bet_chips,
        "min_raise_to": min_raise_chips if "raise" in legal_actions else 0,
        "max_raise_to": max_raise_chips,
        "big_blind": CHIP_SCALE,
        "position": position,
        "players_active": int(observation["active_opponents"]) + 1,
        "players_to_act": min(int(observation.get("players_to_act", 0)),
                               max(0, int(observation["active_opponents"]))),
        "legal_actions": legal_actions,
        "street": observation["street"],
        "seed": 0,
        "history": history,
        "player_id": str(observation["seat_id"]),
        "contestable_pot": min(_chips(_contestable_pot(observation)),
                                _chips(float(observation["pot"]))),
        "table_size": table_size,
    }


class SavedBotPolicy:
    """Adapter for the saved Ivey transfer policy outside the training zoo."""

    __slots__ = ("name", "opponent_stats", "_decider")

    def __init__(self):
        self.name = "pokerbot-saved / Ivey transfer v1"
        self.opponent_stats: dict[str, dict[str, float]] = {}
        self._decider = _saved_decider()

    def set_opponent_stats(self, stats: dict[str, dict[str, float]]) -> None:
        self.opponent_stats = {str(key): dict(value) for key, value in stats.items()}

    def observe_result(self, _net_bb: float) -> None:
        return None

    def decide(self, observation: dict[str, Any]) -> dict[str, Any]:
        translated = translate_observation(observation)
        decision = self._decider(translated)
        action = str(decision.get("action", "fold"))
        if action == "raise":
            target = float(decision["amount"]) / CHIP_SCALE
            engine_min = float(observation["min_raise_to"])
            engine_max = float(observation["max_raise_to"])
            if int(decision["amount"]) == int(translated["max_raise_to"]):
                return {"action": "raise", "raise_to": engine_max}
            if engine_max < engine_min:
                target = engine_max
            else:
                target = min(engine_max, max(engine_min, target))
            return {"action": "raise", "raise_to": target}
        return {"action": action}
