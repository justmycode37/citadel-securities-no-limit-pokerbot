"""Duplicate multi-hand benchmark with persistent policy state and CIs."""

from __future__ import annotations

import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from typing import Any

from .arena import _summarize
from .baselines import BASELINE_NAMES
from .engine import play_hand

BENCHMARK_TABLE_SIZE = 6
MIXED_TABLE_OPPONENT_COUNT = 4
SESSION_HANDS = 50
MIN_CI_SESSIONS = 8
DEFAULT_DEAL_SETS = 40 * SESSION_HANDS
# The legacy single-run champion mode keeps its original 80/120-set budgets.
CHAMPION_DEFAULT_DEAL_SETS = 80
CHAMPION_FINAL_DEFAULT_DEAL_SETS = 120
CHAMPION_VALIDATION_SESSION_HANDS = 10
CHAMPION_FINAL_SESSION_HANDS = 15
# Two-run playoff defaults. With 24 candidates per run, 8 advancing, 80
# common baseline/founder groups, 12 unseen groups, and 12 held-out fossils,
# both ranking panels in stage one bring the default to about 1.39M table hands
# (about 93 minutes at 250 hands/s).
CHAMPION_PLAYOFF_POOL_SIZE = 24
CHAMPION_PLAYOFF_FINALISTS = 8
CHAMPION_PLAYOFF_STAGE1_DEAL_SETS = 24
CHAMPION_PLAYOFF_STAGE2_DEAL_SETS = 120
CHAMPION_PLAYOFF_STAGE3_DEAL_SETS = 360
CHAMPION_PLAYOFF_STAGE1_SESSION_HANDS = 6
CHAMPION_PLAYOFF_STAGE2_SESSION_HANDS = 10
CHAMPION_PLAYOFF_STAGE3_SESSION_HANDS = 10
MAX_WORKERS = 2


def _group_name(seat: dict[str, Any]) -> str:
    if seat.get("benchmark_group"):
        return str(seat["benchmark_group"])
    if seat.get("kind") == "baseline":
        return str(seat.get("name", "unknown"))
    return str(seat.get("name", seat.get("id", "founder")))


def _as_policy(seat: dict[str, Any], seat_id: str):
    from .arena import _build_policy
    enriched = dict(seat)
    enriched["id"] = seat_id
    return _build_policy(enriched)


def _seed_for_domain(domain: str, deal_index: int) -> int:
    data = f"evopoker-heldout-v1:{domain}:{deal_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def _new_raw() -> dict[str, float | int]:
    return {"hands": 0, "vpip_hands": 0, "pfr_hands": 0, "bets": 0, "raises": 0, "calls": 0,
            "folds_to_bet": 0, "faced_bet": 0, "saw_flop": 0, "showdowns": 0,
            "showdown_wins": 0, "bb_won_showdown": 0.0,
            "open_limp_hands": 0, "overlimp_hands": 0}


def _make_lane(candidate: dict[str, Any], opponent: dict[str, Any], candidate_seat: int):
    policies = []
    for seat in range(BENCHMARK_TABLE_SIZE):
        spec = candidate if seat == candidate_seat else opponent
        policies.append(_as_policy(spec, f"seat-{seat}"))
    return policies, [_new_raw() for _ in policies]


def _make_lineup_lane(candidate: dict[str, Any], lineup: list[dict[str, Any]],
                      candidate_seat: int):
    return {
        "candidate_policy": _as_policy(candidate, f"seat-{candidate_seat}"),
        "candidate_raw": _new_raw(),
        "opponent_policies": [
            _as_policy(spec, f"lineup-{index}-candidate-seat-{candidate_seat}")
            for index, spec in enumerate(lineup)
        ],
        "opponent_raw": [_new_raw() for _ in lineup],
    }


def _run_session(args: tuple[dict, list[tuple[str, dict]], int, int, str, float]) -> dict[str, Any]:
    candidate, opponent_groups, start_deal, deal_count, seed_domain, stack_bb = args
    states = {}
    for group, opponent in opponent_groups:
        if opponent.get("kind") == "lineup":
            states[group] = [_make_lineup_lane(candidate, opponent["opponents"], seat)
                             for seat in range(BENCHMARK_TABLE_SIZE)]
        else:
            states[group] = [_make_lane(candidate, opponent, seat)
                             for seat in range(BENCHMARK_TABLE_SIZE)]
    deal_values: list[dict[str, float]] = []
    for deal_index in range(start_deal, start_deal + deal_count):
        seed = _seed_for_domain(seed_domain, deal_index)
        deal_groups: dict[str, float] = {}
        for group, opponent in opponent_groups:
            group_stack_bb = float(opponent.get("stack_bb", stack_bb))
            rotated_values = []
            for candidate_seat, lane_state in enumerate(states[group]):
                ids = [f"seat-{seat}" for seat in range(BENCHMARK_TABLE_SIZE)]
                if opponent.get("kind") == "lineup":
                    policies = [None] * BENCHMARK_TABLE_SIZE
                    raw = [None] * BENCHMARK_TABLE_SIZE
                    policies[candidate_seat] = lane_state["candidate_policy"]
                    raw[candidate_seat] = lane_state["candidate_raw"]
                    ids[candidate_seat] = f"seat-{candidate_seat}"
                    lineup_size = len(lane_state["opponent_policies"])
                    rotation = deal_index % lineup_size
                    for offset in range(lineup_size):
                        lineup_member = (rotation + offset) % lineup_size
                        seat = (candidate_seat + 1 + offset) % BENCHMARK_TABLE_SIZE
                        policies[seat] = lane_state["opponent_policies"][lineup_member]
                        raw[seat] = lane_state["opponent_raw"][lineup_member]
                        ids[seat] = f"{group}/member-{lineup_member}"
                else:
                    policies, raw = lane_state
                if any(int(row["hands"]) for row in raw):
                    prior = [_summarize(row, int(row["hands"])) for row in raw]
                else:
                    prior = [{"hands": 0, "vpip": 0.0, "pfr": 0.0, "af": 0.0,
                              "wtsd": 0.0, "wsd": 0.0, "fold_to_bet": 0.0}
                             for _ in raw]
                for seat, policy in enumerate(policies):
                    if hasattr(policy, "set_opponent_stats"):
                        policy.set_opponent_stats({ids[other]: prior[other]
                                                   for other in range(BENCHMARK_TABLE_SIZE)
                                                   if other != seat})
                net, stats = play_hand(
                    policies, ids, stack_bb=group_stack_bb,
                    button=deal_index % BENCHMARK_TABLE_SIZE, seed=seed,
                )
                for seat in range(BENCHMARK_TABLE_SIZE):
                    for key in raw[seat]:
                        raw[seat][key] = float(raw[seat][key]) + float(stats[seat].get(key, 0))
                    if hasattr(policies[seat], "observe_result"):
                        policies[seat].observe_result(net[seat])
                # Candidate occupies the same lane's designated seat.
                rotated_values.append(net[candidate_seat])
            deal_groups[group] = sum(rotated_values) / BENCHMARK_TABLE_SIZE
        deal_values.append(deal_groups)
    return {"deal_values": deal_values,
            "start_deal": start_deal, "deal_count": deal_count}


def _summary(values: list[float] | list[tuple[float, int]], deals: int) -> dict[str, float | int | None]:
    """Summarize weighted session means, with uncertainty across sessions."""
    samples = []
    for value in values:
        if isinstance(value, tuple):
            session_mean, weight = value
            samples.append((float(session_mean), max(1, int(weight))))
        else:
            samples.append((float(value), 1))
    n = len(samples)
    if not samples:
        return {"bb_per_100": 0.0, "ci95": None, "deals": deals,
                "sessions": 0, "win_rate": 0.0,
                "ci95_status": "unavailable_no_sessions"}
    total_weight = sum(weight for _value, weight in samples)
    mean = sum(value * weight for value, weight in samples) / total_weight
    if n >= MIN_CI_SESSIONS:
        # Sessions remain the independent units. Their deal-weighted residuals
        # estimate uncertainty for the deal-weighted point estimate.
        weighted_residuals = sum((weight * (value - mean)) ** 2
                                 for value, weight in samples)
        standard_error = math.sqrt(n / (n - 1) * weighted_residuals / total_weight**2)
        ci: float | None = 1.96 * standard_error * 100.0
        ci_status = "estimated"
    else:
        ci = None
        ci_status = f"unavailable_fewer_than_{MIN_CI_SESSIONS}_sessions"
    return {"bb_per_100": mean * 100.0, "ci95": ci, "deals": deals,
            "sessions": n, "win_rate": sum(value > 0.0 for value, _weight in samples) / n,
            "ci95_status": ci_status}


def run_benchmark(candidate: dict, opponents: list[dict], n_deal_sets: int,
                  seed_domain: str, workers: int = 1,
                  session_hands: int = SESSION_HANDS) -> dict[str, Any]:
    """Measure a candidate against each group on shared deal seeds.

    Each session lasts up to 50 deal sets. Six persistent duplicate lanes put
    the candidate in every seat across the same seeds and rotate the button on
    every hand, so adaptation and tilt carry without position bias.
    """
    if candidate.get("kind") not in {"genome", "baseline"}:
        raise ValueError("candidate must be a genome or baseline SeatSpec")
    if n_deal_sets < 0:
        raise ValueError("n_deal_sets must be non-negative")
    if workers < 1:
        raise ValueError("workers must be at least one")
    if session_hands < 1:
        raise ValueError("session_hands must be at least one")
    workers = min(workers, MAX_WORKERS)
    if not isinstance(seed_domain, str) or not seed_domain:
        raise ValueError("seed_domain must be a non-empty string")
    if not opponents:
        opponents = [{"kind": "baseline", "id": name, "name": name} for name in BASELINE_NAMES]
    grouped: dict[str, dict] = {}
    for opponent in opponents:
        if opponent.get("kind") == "lineup":
            members = opponent.get("opponents")
            if (not isinstance(members, list)
                    or len(members) != BENCHMARK_TABLE_SIZE - 1
                    or any(not isinstance(member, dict)
                           or member.get("kind") not in {
                               "genome", "baseline", "unseen", "saved_bot"}
                           for member in members)):
                raise ValueError(f"invalid opponent lineup SeatSpec: {opponent!r}")
        elif opponent.get("kind") not in {"genome", "baseline", "unseen", "saved_bot"}:
            raise ValueError(f"invalid opponent SeatSpec: {opponent!r}")
        grouped.setdefault(_group_name(opponent), opponent)
    group_rows = sorted(grouped.items())
    tasks = [(candidate, group_rows, start, min(session_hands, n_deal_sets - start),
              seed_domain, 100.0)
             for start in range(0, n_deal_sets, session_hands)]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            session_rows = list(pool.map(_run_session, tasks))
    else:
        session_rows = [_run_session(task) for task in tasks]
    by_group_values: dict[str, list[tuple[float, int]]] = defaultdict(list)
    overall: list[tuple[float, int]] = []
    session_results = []
    for row in session_rows:
        group_session_values: dict[str, list[float]] = defaultdict(list)
        for groups in row["deal_values"]:
            for group, value in groups.items():
                group_session_values[group].append(value)
        session_means = {}
        for group, values in group_session_values.items():
            if values:
                session_mean = sum(values) / len(values)
                by_group_values[group].append((session_mean, len(values)))
                session_means[group] = session_mean
        session_results.append({
            "start_deal": row["start_deal"],
            "deal_count": row["deal_count"],
            "by_opponent_group": {
                group: value * 100.0 for group, value in sorted(session_means.items())
            },
        })
        if session_means:
            overall.append((sum(session_means.values()) / len(session_means),
                            len(row["deal_values"])))
    by_group = {group: _summary(values, n_deal_sets)
                for group, values in sorted(by_group_values.items())}
    return {
        **_summary(overall, n_deal_sets),
        "seed_domain": seed_domain,
        "workers": workers,
        "table_size": BENCHMARK_TABLE_SIZE,
        "session_hands": session_hands,
        "sessions": len(session_rows),
        "by_opponent_group": by_group,
        "session_results": session_results,
    }


def _run_mixed_session(args: tuple[dict, list[dict], int, int, str, float]) -> dict[str, Any]:
    candidate, opponents, start_deal, deal_count, seed_domain, stack_bb = args
    table_size = len(opponents) + 1
    lanes = []
    for candidate_seat in range(table_size):
        candidate_policy = _as_policy(candidate, f"candidate-{candidate_seat}")
        opponent_policies = [
            _as_policy(spec, f"opponent-{index}-lane-{candidate_seat}")
            for index, spec in enumerate(opponents)
        ]
        lanes.append((candidate_seat, candidate_policy, _new_raw(),
                      opponent_policies, [_new_raw() for _ in opponent_policies]))

    deal_values: list[float] = []
    for deal_index in range(start_deal, start_deal + deal_count):
        seed = _seed_for_domain(seed_domain, deal_index)
        rotated_values = []
        opponent_rotation = deal_index % len(opponents)
        opponent_order = [(opponent_rotation + offset) % len(opponents)
                          for offset in range(len(opponents))]
        for candidate_seat, candidate_policy, candidate_raw, opponent_policies, opponent_raw in lanes:
            policies: list[Any] = [None] * table_size
            raw: list[dict[str, float | int]] = [None] * table_size  # type: ignore[list-item]
            policies[candidate_seat] = candidate_policy
            raw[candidate_seat] = candidate_raw
            for offset, opponent_index in enumerate(opponent_order):
                seat = (candidate_seat + 1 + offset) % table_size
                policies[seat] = opponent_policies[opponent_index]
                raw[seat] = opponent_raw[opponent_index]
            prior = [_summarize(row, int(row["hands"])) if int(row["hands"]) else
                     {"hands": 0, "vpip": 0.0, "pfr": 0.0, "af": 0.0,
                      "wtsd": 0.0, "wsd": 0.0, "fold_to_bet": 0.0,
                      "open_limp": 0.0, "overlimp": 0.0,
                      "open_limp_hands": 0, "overlimp_hands": 0}
                     for row in raw]
            for seat, policy in enumerate(policies):
                if hasattr(policy, "set_opponent_stats"):
                    policy.set_opponent_stats({f"seat-{other}": prior[other]
                                               for other in range(table_size)
                                               if other != seat})
            ids = [f"seat-{seat}" for seat in range(table_size)]
            net, stats = play_hand(policies, ids, stack_bb=stack_bb,
                                   button=deal_index % table_size, seed=seed)
            for seat in range(table_size):
                for key in raw[seat]:
                    raw[seat][key] = float(raw[seat][key]) + float(stats[seat].get(key, 0))
                if hasattr(policies[seat], "observe_result"):
                    policies[seat].observe_result(net[seat])
            rotated_values.append(net[candidate_seat])
        deal_values.append(sum(rotated_values) / table_size)
    return {"deal_values": deal_values, "start_deal": start_deal,
            "deal_count": deal_count}


def run_mixed_table_benchmark(candidate: dict, opponents: list[dict], n_deal_sets: int,
                              seed_domain: str, workers: int = 1,
                              session_hands: int = SESSION_HANDS) -> dict[str, Any]:
    """Benchmark one candidate in a fixed mixed table with all seats rotated."""
    if candidate.get("kind") not in {"genome", "baseline"}:
        raise ValueError("candidate must be a genome or baseline SeatSpec")
    if not opponents or any(opponent.get("kind") not in {"genome", "baseline"}
                            for opponent in opponents):
        raise ValueError("mixed table requires one or more valid opponent SeatSpecs")
    if len(opponents) + 1 > 9:
        raise ValueError("mixed table cannot exceed nine seats")
    if n_deal_sets < 0:
        raise ValueError("n_deal_sets must be non-negative")
    if workers < 1:
        raise ValueError("workers must be at least one")
    if session_hands < 1:
        raise ValueError("session_hands must be at least one")
    if not isinstance(seed_domain, str) or not seed_domain:
        raise ValueError("seed_domain must be a non-empty string")
    workers = min(workers, MAX_WORKERS)
    tasks = [(candidate, opponents, start, min(session_hands, n_deal_sets - start),
              seed_domain, 100.0)
             for start in range(0, n_deal_sets, session_hands)]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            session_rows = list(pool.map(_run_mixed_session, tasks))
    else:
        session_rows = [_run_mixed_session(task) for task in tasks]
    overall = []
    for row in session_rows:
        values = row["deal_values"]
        if values:
            overall.append((sum(values) / len(values), len(values)))
    label = "mixed / " + " + ".join(str(opponent.get("name", opponent.get("id", "opponent")))
                                      for opponent in opponents)
    return {
        **_summary(overall, n_deal_sets),
        "seed_domain": seed_domain,
        "workers": workers,
        "table_size": len(opponents) + 1,
        "session_hands": session_hands,
        "sessions": len(session_rows),
        "opponent_group": label,
        "opponents": [str(opponent.get("name", opponent.get("id", "opponent")))
                      for opponent in opponents],
    }
