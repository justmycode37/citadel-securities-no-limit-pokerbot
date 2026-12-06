"""Versioned champion-only opponents kept outside the training baseline zoo."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from .equity import postflop_equity, preflop_strength

UNSEEN_PANEL_VERSION = "evopoker-unseen-v1"
UNSEEN_SEED_DOMAIN = "evopoker-unseen-policy-v1"
UNSEEN_FAMILIES = (
    "limp-first",
    "short-stack-pushfold",
    "multiway-fit-or-fold",
    "position-weighted-pressure",
)


def _family_seed(family: str) -> int:
    payload = f"{UNSEEN_SEED_DOMAIN}:{family}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


class UnseenPolicy:
    """Small hand-coded archetypes with stable seed-derived parameters.

    These are deliberately not registered in ``BASELINE_NAMES``: the training
    ecology only samples that registry, while these policies are instantiated
    by the champion evaluator alone.
    """

    __slots__ = ("name", "family", "seed", "opponent_stats", "_open_cutoff",
                 "_call_cushion", "_pressure_frequency")

    def __init__(self, family: str, seed: int):
        if family not in UNSEEN_FAMILIES:
            raise ValueError(f"unknown unseen policy family {family!r}")
        self.name = f"unseen-{family}"
        self.family = family
        self.seed = int(seed)
        self.opponent_stats: dict[str, dict[str, float]] = {}
        rng = random.Random(self.seed)
        self._open_cutoff = rng.uniform(0.67, 0.78)
        self._call_cushion = rng.uniform(0.025, 0.075)
        self._pressure_frequency = rng.uniform(0.12, 0.24)

    def set_opponent_stats(self, stats: dict[str, dict[str, float]]) -> None:
        self.opponent_stats = {str(key): dict(value) for key, value in stats.items()}

    def observe_result(self, _net_bb: float) -> None:
        return None

    @staticmethod
    def _raise(obs: dict[str, Any], size_fraction: float = 0.55) -> dict[str, Any]:
        # Raise-to amounts are cumulative street contributions.  The new raise
        # increment is measured from the table's current bet, including when
        # this player is facing a bet or raise.
        target = float(obs["current_bet"]) + max(
            float(obs["min_raise_size"]),
            (float(obs["pot"]) + float(obs["call_amount"])) * size_fraction)
        target = min(float(obs["max_raise_to"]),
                     max(float(obs["min_raise_to"]), target))
        return {"action": "raise", "raise_to": target}

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        rng = obs["rng"]
        if not isinstance(rng, random.Random):
            raise TypeError("unseen policy requires obs['rng'] to be random.Random")
        call = float(obs["call_amount"])
        strength = preflop_strength(tuple(obs["hole"]))
        if obs["street"] == "preflop":
            return self._preflop(obs, rng, strength, call)
        equity = postflop_equity(tuple(obs["hole"]), tuple(obs["board"]),
                                 max(1, int(obs["active_opponents"])), 0.0, 0.5)
        return self._postflop(obs, rng, equity, call)

    def _preflop(self, obs: dict[str, Any], rng: random.Random,
                 strength: float, call: float) -> dict[str, Any]:
        family = self.family
        late = obs["position"] in {"BTN", "CO", "HJ"}
        history = [action for action in obs["action_history"]
                   if action["street"] == "preflop"]
        faced_raise = any(action["action"] in {"bet", "raise", "all_in", "jam"}
                          for action in history)
        limpers = any(action["action"] == "call" for action in history)
        unopened = not faced_raise and not limpers
        stack = float(obs["stack_start"])

        if family == "short-stack-pushfold":
            cutoff = (0.72 if stack <= 50.0 else 0.89) + (0.025 if faced_raise else 0.0)
            if strength >= cutoff:
                if obs["can_raise"]:
                    return {"action": "all_in"}
                return {"action": "call"} if call > 0.0 else {"action": "check"}
            return {"action": "fold"} if call > 0.0 else {"action": "check"}

        if family == "limp-first":
            if not faced_raise and call <= 3.0 and strength >= 0.32:
                return {"action": "call"} if call > 0.0 else {"action": "check"}
            if strength >= 0.94 and obs["can_raise"]:
                return self._raise(obs, 0.72)
            if call > 0.0 and strength >= 0.84 and call <= 2.5:
                return {"action": "call"}
            return {"action": "fold"} if call > 0.0 else {"action": "check"}

        if family == "multiway-fit-or-fold":
            cutoff = self._open_cutoff - (0.075 if late else 0.0)
            if call > 0.0:
                cutoff += 0.10 + (0.035 if faced_raise else 0.0)
            if strength >= cutoff:
                if obs["can_raise"] and unopened:
                    return self._raise(obs, 0.60)
                if obs["can_raise"] and strength >= 0.94:
                    return self._raise(obs, 0.60)
                return {"action": "call"} if call > 0.0 else {"action": "check"}
            return {"action": "fold"} if call > 0.0 else {"action": "check"}

        # Position-weighted pressure opens the cutoff/button widely. When
        # facing a raise, continuation tightens with both pot odds and the
        # fraction of the remaining stack required to call.
        cutoff = (0.53 if late else 0.70) + (0.08 if faced_raise else 0.0)
        if faced_raise:
            price = call / max(1e-9, float(obs["pot"]) + call)
            stack_at_risk = min(1.0, call / max(1e-9, float(obs["stack"])))
            cutoff += 0.45 * price + 0.35 * stack_at_risk
        if strength >= cutoff:
            if obs["can_raise"] and (not faced_raise or rng.random() < self._pressure_frequency):
                return self._raise(obs, 0.62)
            return {"action": "call"} if call > 0.0 else {"action": "check"}
        return {"action": "fold"} if call > 0.0 else {"action": "check"}

    def _postflop(self, obs: dict[str, Any], rng: random.Random,
                  equity: float, call: float) -> dict[str, Any]:
        price = call / max(1e-9, float(obs["pot"]) + call)
        family = self.family
        if call > 0.0:
            if family == "multiway-fit-or-fold":
                cutoff = price + 0.095
            elif family == "short-stack-pushfold":
                cutoff = max(0.24, price + 0.03)
            else:
                cutoff = price + self._call_cushion
            if equity >= cutoff:
                if (family == "short-stack-pushfold" and obs["can_raise"]
                        and equity > 0.79):
                    return {"action": "all_in"}
                if (family == "position-weighted-pressure" and obs["can_raise"]
                        and equity > 0.80 and rng.random() < self._pressure_frequency):
                    return self._raise(obs, 0.64)
                return {"action": "call"}
            return {"action": "fold"}

        if family == "limp-first":
            # Limp-first is deliberately pot-control oriented after the flop.
            return self._raise(obs, 0.30) if obs["can_raise"] and equity >= 0.83 else {"action": "check"}
        if family == "short-stack-pushfold":
            if obs["can_raise"] and equity >= 0.72:
                return {"action": "all_in"}
            return {"action": "check"}
        if family == "multiway-fit-or-fold":
            return self._raise(obs, 0.38) if obs["can_raise"] and equity >= 0.80 else {"action": "check"}
        if obs["can_raise"] and (equity >= 0.62 or rng.random() < self._pressure_frequency):
            return self._raise(obs, 0.58)
        return {"action": "check"}


def unseen_panel() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return deterministic family rows, mixed lineups, and provenance."""
    stack_depths = (100.0, 40.0)
    members: list[dict[str, Any]] = []
    policy_specs: dict[str, dict[str, Any]] = {}
    provenance_members = []
    for family in UNSEEN_FAMILIES:
        seed = _family_seed(family)
        spec = {
            "kind": "unseen", "id": f"unseen:{family}:v1",
            "name": f"unseen-{family}", "family": family,
            "policy_seed": seed, "policy_version": UNSEEN_PANEL_VERSION,
        }
        policy_specs[family] = spec
        provenance_members.append({
            "id": spec["id"], "name": spec["name"], "family": family,
            "seed": seed, "policy_version": UNSEEN_PANEL_VERSION,
            "description": _FAMILY_DESCRIPTIONS[family],
        })
        for stack_bb in stack_depths:
            members.append({**spec, "stack_bb": stack_bb,
                            "benchmark_group": f"unseen / {family} / {stack_bb:g}bb"})

    saved = {
        "kind": "saved_bot", "id": "unseen:pokerbot-saved:ivey-transfer-v1",
        "name": "pokerbot-saved / Ivey transfer v1", "family": "pokerbot-saved",
        "policy_version": "ivey-transfer-v1",
    }
    provenance_members.append({
        "id": saved["id"], "name": saved["name"], "family": saved["family"],
        "seed": None, "policy_version": saved["policy_version"],
        "seed_source": "fixed checksummed checkpoint; no per-policy seed",
        "description": "Independent saved Ivey transfer bot, adapted in process to evopoker observations.",
    })
    policy_specs["pokerbot-saved"] = saved
    for stack_bb in stack_depths:
        members.append({**saved, "stack_bb": stack_bb,
                        "benchmark_group": f"unseen / pokerbot-saved / {stack_bb:g}bb"})

    lineup_specs = [policy_specs[family] for family in UNSEEN_FAMILIES] + [saved]
    for stack_bb in stack_depths:
        members.append({
            "kind": "lineup", "id": f"unseen:mixed-five:v1:{stack_bb:g}bb",
            "name": "mixed unseen five-family lineup", "opponents": lineup_specs,
            "stack_bb": stack_bb,
            "benchmark_group": f"unseen / mixed five-family lineup / {stack_bb:g}bb",
        })

    provenance = {
        "version": UNSEEN_PANEL_VERSION,
        "seed_domain": UNSEEN_SEED_DOMAIN,
        "stack_depths_bb": list(stack_depths),
        "families": provenance_members,
        "lineups": [{
            "name": "mixed unseen five-family lineup",
            "members": [spec["name"] for spec in lineup_specs],
            "seeds": [spec.get("policy_seed") for spec in lineup_specs],
            "stack_bb": stack_bb,
        } for stack_bb in stack_depths],
        "construction": (
            "Champion-only hand-coded families and the independent in-process saved bot; "
            "the custom families are absent from BASELINE_NAMES and the saved bot is not "
            "part of evopoker training. Each family seed is SHA-256-derived from the "
            "versioned unseen policy seed domain."
        ),
    }
    return members, provenance


_FAMILY_DESCRIPTIONS = {
    "limp-first": "Enters small unopened pots by limping and uses a postflop pot-control line.",
    "short-stack-pushfold": "Uses a stack-depth-sensitive jam-or-fold preflop range and commitment postflop.",
    "multiway-fit-or-fold": "Uses wider late-position entries and a high postflop continuation threshold.",
    "position-weighted-pressure": "Opens more hands late and mixes pressure raises with price-aware calls.",
}
