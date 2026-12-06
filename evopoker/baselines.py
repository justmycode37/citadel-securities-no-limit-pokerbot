"""Deterministic baseline policy zoo for training and held-out evaluation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .equity import postflop_equity, preflop_class, preflop_strength
from .policy import GenomePolicy, STRATEGY_GENES

BASELINE_NAMES = (
    "random-legal", "calling-station", "nit", "maniac", "tag", "lag", "pot-odds",
    "limp-punisher",
)
_REFERENCE_PATH = Path(__file__).with_name("reference_genes.json")


def _read_reference_genes() -> dict[str, float]:
    try:
        with _REFERENCE_PATH.open(encoding="utf-8") as file:
            data = json.load(file)
        genes = data["phenotype"] if "phenotype" in data else data
        if set(genes) == set(STRATEGY_GENES):
            return {key: float(genes[key]) for key in STRATEGY_GENES}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {
        "pf_open_early": 0.24, "pf_open_late": 0.34, "pf_open_sb": 0.26,
        "pf_bb_defend": 0.40, "pf_call_vs_raise": 0.28, "pf_3bet_value": 0.36,
        "pf_3bet_bluff": 0.08, "pf_4bet_jam": 0.16, "pf_limp": 0.0,
        "pf_open_size": 0.18, "pf_3bet_size": 0.25, "pf_short_jam": 0.20,
        "post_value_threshold": 0.28, "post_call_margin": 0.34,
        "post_raise_threshold": 0.37, "post_slowplay": 0.04,
        "post_bet_size": 0.30, "post_polar_size": 0.22,
        "post_commit_spr": 0.42, "post_draw_respect": 0.48,
        "agg_cbet_flop": 0.63, "agg_barrel_turn": 0.36,
        "agg_river_bluff": 0.08, "agg_semibluff": 0.44,
        "agg_check_raise": 0.12, "agg_float": 0.12, "agg_donk": 0.02,
        "agg_fold_to_pressure": 0.58, "ada_model_weight": 0.48,
        "ada_vs_station": 0.78, "ada_vs_nit": 0.58, "ada_vs_maniac": 0.60,
        "ada_position": 0.70, "ada_stack_depth": 0.52, "ada_tilt": 0.0,
        "ada_mix_temperature": 0.025,
    }


REFERENCE_GENES = _read_reference_genes()


class BaselinePolicy:
    __slots__ = ("name", "opponent_stats", "_tag")

    def __init__(self, name: str):
        if name not in BASELINE_NAMES:
            raise ValueError(f"unknown baseline {name!r}; choose one of {', '.join(BASELINE_NAMES)}")
        self.name = name
        self.opponent_stats: dict[str, dict[str, float]] = {}
        self._tag = (GenomePolicy(dict(REFERENCE_GENES))
                     if name in {"tag", "limp-punisher"} else None)

    def set_opponent_stats(self, stats: dict[str, dict[str, float]]) -> None:
        self.opponent_stats = {str(key): dict(value) for key, value in stats.items()}
        if self._tag is not None:
            self._tag.set_opponent_stats(self.opponent_stats)

    def observe_result(self, net_bb: float) -> None:
        if self._tag is not None:
            self._tag.observe_result(net_bb)

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        rng = obs.get("rng")
        if not isinstance(rng, random.Random):
            rng = random.Random(0)
        if self.name == "random-legal":
            return self._random_legal(obs, rng)
        if self.name == "tag":
            # The TAG baseline uses the same fully specified mapping as the
            # reference evolved phenotype, so the zoo and sanity benchmark agree.
            return self._tag.decide(obs)
        if self.name == "limp-punisher":
            if obs["street"] == "preflop":
                history = [action for action in obs["action_history"]
                           if action["street"] == "preflop"]
                raises = sum(action["action"] in {"bet", "raise", "all_in", "jam"}
                             for action in history)
                limpers = sum(action["action"] == "call" for action in history)
                if raises == 0 and limpers:
                    return self._limp_punisher_isolation(obs, tuple(obs["hole"]), limpers)
            # The rest of this bot follows the complete TAG policy, including
            # its postflop lines and decisions facing a raise.
            return self._tag.decide(obs)
        hole = tuple(obs["hole"])
        strength = preflop_strength(hole)
        if obs["street"] == "preflop":
            return self._preflop(obs, rng, strength)
        equity = postflop_equity(hole, tuple(obs["board"]), int(obs["active_opponents"]),
                                 0.0, 0.5)
        return self._postflop(obs, rng, equity)

    def _preflop(self, obs: dict[str, Any], rng: random.Random, strength: float) -> dict[str, Any]:
        name = self.name
        call = float(obs["call_amount"])
        pos = obs["position"]
        late = pos in {"BTN", "CO", "HJ"}
        history = [action for action in obs["action_history"]
                   if action["street"] == "preflop"]
        raises = sum(action["action"] in {"bet", "raise", "all_in", "jam"}
                     for action in history)
        limpers = sum(action["action"] == "call" for action in history)
        if raises == 0 and limpers:
            return self._limped_pot_action(obs, strength, limpers)
        if name == "calling-station":
            if call <= 1e-12:
                if strength > 0.90 and obs["can_raise"] and rng.random() < 0.15:
                    return {"action": "raise", "raise_to": max(2.0, float(obs["min_raise_to"]))}
                return {"action": "check"}
            return {"action": "call"} if strength > 0.08 else {"action": "fold"}
        if name == "nit":
            cutoff = 0.95 if pos.startswith("UTG") or pos == "MP" else 0.84
            if call > 0:
                cutoff += 0.04
            if strength >= cutoff:
                if obs["can_raise"] and (call <= 1e-12 or strength > 0.98):
                    return {"action": "raise", "raise_to": max(float(obs["min_raise_to"]), 2.3 * float(obs["current_bet"]))}
                return {"action": "call"}
            return {"action": "fold" if call > 0 else "check"}
        if name == "maniac":
            if obs["can_raise"] and rng.random() < (0.78 if call <= 0 else 0.60):
                return {"action": "raise", "raise_to": float(obs["max_raise_to"]) if rng.random() < 0.08 else max(float(obs["min_raise_to"]), 3.0 * float(obs["current_bet"]))}
            return {"action": "call"} if call > 0 and (strength > 0.10 or rng.random() < 0.75) else {"action": "check"}
        if name == "lag":
            cutoff = 0.46 if late else 0.68
            if call > 0:
                cutoff += 0.10
            if strength >= cutoff:
                if obs["can_raise"] and (call <= 0 or strength > 0.83):
                    return {"action": "raise", "raise_to": max(float(obs["min_raise_to"]), 3.0 * float(obs["current_bet"]))}
                return {"action": "call"}
            return {"action": "fold" if call > 0 else "check"}
        if name == "pot-odds":
            cutoff = 0.70 if late else 0.82
            if call > 0:
                cutoff += 0.10
            if strength >= cutoff:
                return {"action": "raise", "raise_to": max(float(obs["min_raise_to"]), 2.6 * float(obs["current_bet"]))} if obs["can_raise"] and strength > 0.94 else {"action": "call"}
            return {"action": "fold" if call > 0 else "check"}
        return {"action": "fold" if call > 0 else "check"}

    def _limped_pot_action(self, obs: dict[str, Any], strength: float,
                           limpers: int) -> dict[str, Any]:
        """Use an explicit isolation and overlimp plan after callers enter."""
        name = self.name
        position = obs["position"]
        late = position in {"BTN", "CO", "HJ"}
        call = max(0.0, float(obs["call_amount"]))
        can_raise = bool(obs["can_raise"])

        # The standard rule bots keep their own broad strategic tendencies,
        # but now enter a limped pot through ranges distinct from open-raises.
        isolate = {
            "calling-station": 0.03,
            "nit": 0.10 if late else 0.05,
            "maniac": 0.78,
            "lag": 0.42 if late else 0.23,
            "pot-odds": 0.22 if late else 0.12,
        }.get(name, 0.20)
        overlimp = {
            "calling-station": 0.92,
            "nit": 0.16 if late else 0.08,
            "maniac": 0.94,
            "lag": 0.62 if late else 0.42,
            "pot-odds": 0.34 if late else 0.22,
        }.get(name, 0.35)

        if strength >= 1.0 - isolate:
            if can_raise:
                target = 4.0 + max(1, limpers)
                target = min(float(obs["max_raise_to"]),
                             max(float(obs["min_raise_to"]), target))
                return {"action": "raise", "raise_to": target}
            return {"action": "call"} if call > 1e-12 else {"action": "check"}
        if call <= 1e-12:
            return {"action": "check"}
        if strength >= 1.0 - overlimp:
            return {"action": "call"}
        return {"action": "fold"}

    def _limp_punisher_isolation(self, obs: dict[str, Any],
                                 hole: tuple[int, int], limpers: int) -> dict[str, Any]:
        position = obs["position"]
        if position in {"BTN", "CO", "HJ"}:
            isolate_frequency = 0.25
        elif position == "BB":
            isolate_frequency = 0.18
        elif position == "SB":
            isolate_frequency = 0.14
        else:
            isolate_frequency = 0.12
        strength = preflop_strength(hole)
        call = max(0.0, float(obs["call_amount"]))
        if strength >= 1.0 - isolate_frequency:
            if obs["can_raise"]:
                target = 4.0 + limpers
                target = min(float(obs["max_raise_to"]),
                             max(float(obs["min_raise_to"]), target))
                return {"action": "raise", "raise_to": target}
            return {"action": "call"} if call > 1e-12 else {"action": "check"}
        if call <= 1e-12:
            return {"action": "check"}
        if call <= 1.5 and _is_speculative_overlimp(hole):
            return {"action": "call"}
        return {"action": "fold"}

    def _postflop(self, obs: dict[str, Any], rng: random.Random, equity: float) -> dict[str, Any]:
        name = self.name
        call = float(obs["call_amount"])
        pot = max(1.0, float(obs["pot"]))
        if name == "calling-station":
            if call > 0:
                return {"action": "call"} if equity > 0.12 else {"action": "fold"}
            return {"action": "bet", "raise_to": min(float(obs["max_raise_to"]), float(obs["min_raise_to"]) + pot * 0.35)} if equity > 0.84 and obs["can_raise"] and rng.random() < 0.35 else {"action": "check"}
        if name == "nit":
            if call > 0:
                return {"action": "call"} if equity >= 0.68 else {"action": "fold"}
            if equity >= 0.73 and obs["can_raise"]:
                return {"action": "bet", "raise_to": min(float(obs["max_raise_to"]), float(obs["round_contribution"]) + pot * 0.70)}
            return {"action": "check"}
        if name == "maniac":
            if call > 0 and obs["can_raise"] and rng.random() < 0.42:
                return {"action": "raise", "raise_to": float(obs["max_raise_to"]) if rng.random() < 0.08 else float(obs["min_raise_to"]) + pot}
            if call > 0:
                return {"action": "call"} if equity > 0.18 or rng.random() < 0.5 else {"action": "fold"}
            if obs["can_raise"] and rng.random() < 0.72:
                return {"action": "bet", "raise_to": float(obs["round_contribution"]) + pot * (1.2 if rng.random() < 0.15 else 0.6)}
            return {"action": "check"}
        if name == "lag":
            if call > 0:
                if obs["can_raise"] and equity > 0.76 and rng.random() < 0.35:
                    return {"action": "raise", "raise_to": float(obs["min_raise_to"]) + pot}
                return {"action": "call"} if equity > 0.27 else {"action": "fold"}
            if obs["can_raise"] and (equity > 0.55 or rng.random() < 0.32):
                return {"action": "bet", "raise_to": float(obs["round_contribution"]) + pot * 0.72}
            return {"action": "check"}
        if name == "pot-odds":
            if call > 0:
                odds = call / max(1e-9, pot + call)
                return {"action": "call"} if equity >= odds + 0.025 else {"action": "fold"}
            if equity > 0.68 and obs["can_raise"]:
                return {"action": "bet", "raise_to": float(obs["round_contribution"]) + pot * 0.65}
            return {"action": "check"}
        return {"action": "check"}

    @staticmethod
    def _random_legal(obs: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        actions = [({"action": "call"} if obs["call_amount"] > 0 else {"action": "check"})]
        if obs["call_amount"] > 0:
            actions.append({"action": "fold"})
        if obs["can_raise"]:
            actions.extend([
                {"action": "raise", "raise_to": float(obs["min_raise_to"])},
                {"action": "all_in"},
            ])
        return rng.choice(actions)


def make_baseline(name: str) -> BaselinePolicy:
    return BaselinePolicy(name)


def baseline_names() -> tuple[str, ...]:
    return BASELINE_NAMES


def baseline_zoo() -> dict[str, BaselinePolicy]:
    return {name: BaselinePolicy(name) for name in BASELINE_NAMES}


def _is_speculative_overlimp(hole: tuple[int, int]) -> bool:
    """Recognize suited aces, small pairs, and connected suited hands."""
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

