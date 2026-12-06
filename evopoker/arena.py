"""Stable table entry point consumed by the biology simulator."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from .baselines import make_baseline
from .engine import play_hand
from .policy import GenomePolicy

SeatSpec = dict[str, Any]


@dataclass(frozen=True)
class Climate:
    stack_bb: float = 100.0
    ante_bb: float = 0.0
    table_size: int = 6

    def __post_init__(self) -> None:
        if self.stack_bb <= 0:
            raise ValueError("stack_bb must be positive")
        if self.ante_bb < 0:
            raise ValueError("ante_bb must be non-negative")
        if not 2 <= self.table_size <= 9:
            raise ValueError("table_size must be between 2 and 9")


@dataclass
class TableResult:
    net_bb: list[float]
    hands: int
    stats: list[dict[str, float | int]]


def _seed_for(seed: int, hand_number: int) -> int:
    payload = f"evopoker-table-v1:{seed}:{hand_number}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _build_policy(seat: SeatSpec):
    kind = seat.get("kind")
    if kind == "genome":
        return GenomePolicy(seat.get("phenotype"), float(seat.get("load_noise", 0.0)))
    if kind == "baseline":
        return make_baseline(str(seat.get("name", "")))
    if kind == "unseen":
        from .unseen import UnseenPolicy
        return UnseenPolicy(str(seat.get("family", "")), int(seat.get("policy_seed", 0)))
    if kind == "saved_bot":
        from .saved_bot_adapter import SavedBotPolicy
        return SavedBotPolicy()
    raise ValueError(f"unknown seat kind {kind!r}")


def _summarize(raw: dict[str, float | int], hands: int) -> dict[str, float | int]:
    vpip_hands = int(raw["vpip_hands"])
    pfr_hands = int(raw["pfr_hands"])
    calls = int(raw["calls"])
    aggression = int(raw["bets"]) + int(raw["raises"])
    showdowns = int(raw["showdowns"])
    saw_flop = int(raw["saw_flop"])
    faced_bet = int(raw["faced_bet"])
    open_limp_hands = int(raw.get("open_limp_hands", 0))
    overlimp_hands = int(raw.get("overlimp_hands", 0))
    return {
        "vpip": vpip_hands / hands,
        "pfr": pfr_hands / hands,
        "af": aggression / max(1, calls),
        "wtsd": showdowns / max(1, saw_flop),
        "wsd": int(raw["showdown_wins"]) / max(1, showdowns),
        "fold_to_bet": int(raw["folds_to_bet"]) / max(1, faced_bet),
        "bb_won_showdown": float(raw["bb_won_showdown"]),
        "hands": hands,
        "vpip_hands": vpip_hands,
        "pfr_hands": pfr_hands,
        "showdowns": showdowns,
        "showdown_wins": int(raw["showdown_wins"]),
        "saw_flop": saw_flop,
        "bets": int(raw["bets"]),
        "raises": int(raw["raises"]),
        "calls": calls,
        "folds_to_bet": int(raw["folds_to_bet"]),
        "faced_bet": faced_bet,
        "open_limp": open_limp_hands / hands,
        "overlimp": overlimp_hands / hands,
        "open_limp_hands": open_limp_hands,
        "overlimp_hands": overlimp_hands,
    }


def play_table(seats: list[SeatSpec], n_hands: int, climate: Climate,
               seed: int) -> TableResult:
    """Play deterministic cash-format hands at one table.

    Stacks reset to ``climate.stack_bb`` each hand.  Statistics returned for
    each seat are cumulative rates/counts; net_bb is the sum of per-hand net
    results in big blinds.
    """
    # climate.table_size is the target size; small or crashed demes may seat
    # fewer players, so any table of 2..table_size seats is valid.
    if not 2 <= len(seats) <= climate.table_size:
        raise ValueError(
            f"expected 2..{climate.table_size} seats, got {len(seats)}")
    if n_hands < 0:
        raise ValueError("n_hands must be non-negative")
    if n_hands == 0:
        return TableResult([0.0] * len(seats), 0, [
            {"vpip": 0.0, "pfr": 0.0, "af": 0.0, "wtsd": 0.0, "wsd": 0.0,
             "fold_to_bet": 0.0, "bb_won_showdown": 0.0, "hands": 0,
             "open_limp": 0.0, "overlimp": 0.0,
             "open_limp_hands": 0, "overlimp_hands": 0}
            for _ in seats
        ])
    ids = [str(seat.get("id", i)) for i, seat in enumerate(seats)]
    if len(set(ids)) != len(ids):
        raise ValueError("seat ids must be unique at a table")
    policies = [_build_policy(seat) for seat in seats]
    raw: list[dict[str, float | int]] = [
        {"vpip_hands": 0, "pfr_hands": 0, "bets": 0, "raises": 0, "calls": 0,
         "folds_to_bet": 0, "faced_bet": 0, "saw_flop": 0, "showdowns": 0,
         "showdown_wins": 0, "bb_won_showdown": 0.0,
         "open_limp_hands": 0, "overlimp_hands": 0}
        for _ in seats
    ]
    totals = [0.0] * len(seats)
    for hand_number in range(n_hands):
        # Materialize each historical seat profile once per hand; the old
        # nested loop summarized the same raw rows once for every opponent.
        if hand_number:
            prior_stats = [_summarize(row, hand_number) for row in raw]
        else:
            prior_stats = [{"hands": 0, "vpip": 0.0, "pfr": 0.0,
                            "af": 0.0, "wtsd": 0.0, "wsd": 0.0,
                            "fold_to_bet": 0.0} for _ in seats]
        for i, policy in enumerate(policies):
            if hasattr(policy, "set_opponent_stats"):
                observed = {seat_id: prior_stats[j] for j, seat_id in enumerate(ids) if i != j}
                policy.set_opponent_stats(observed)
        net, hand_stats = play_hand(
            policies, ids, climate.stack_bb, climate.ante_bb,
            button=hand_number % len(seats), seed=_seed_for(seed, hand_number),
        )
        for i in range(len(seats)):
            totals[i] += net[i]
            for key in raw[i]:
                raw[i][key] = float(raw[i][key]) + float(hand_stats[i][key])
            if hasattr(policies[i], "observe_result"):
                policies[i].observe_result(net[i])
    result_stats = [_summarize(row, n_hands) for row in raw]
    return TableResult(totals, n_hands, result_stats)

