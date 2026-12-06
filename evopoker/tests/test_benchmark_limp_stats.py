import unittest
from unittest.mock import patch

from evopoker.arena import Climate, play_table
from evopoker.benchmark import run_benchmark
from evopoker.engine import play_hand


def _limp_then_check(_policy, observation):
    return {"action": "call" if observation["street"] == "preflop" else "check"}


class LimpTraceStatsTests(unittest.TestCase):
    def test_preflop_call_trace_distinguishes_open_limp_and_overlimp(self):
        with patch("evopoker.engine._call_policy", side_effect=_limp_then_check):
            _net, stats, details = play_hand(
                [None] * 6, [f"seat-{seat}" for seat in range(6)],
                button=0, seed=101, details=True)

        actions = [action for action in details["actions"] if action["street"] == "preflop"]
        self.assertEqual(actions[0]["preflop_call_type"], "open_limp")
        self.assertEqual(actions[1]["preflop_call_type"], "overlimp")
        self.assertEqual(stats[3]["open_limp_hands"], 1)
        self.assertEqual(stats[4]["overlimp_hands"], 1)
        self.assertEqual(stats[3]["open_limp"], 1.0)
        self.assertEqual(stats[4]["overlimp"], 1.0)
        self.assertEqual(stats[2]["overlimp_hands"], 0)  # BB checks its option for free.

    def test_table_stats_add_rates_and_zero_hand_stats(self):
        seats = [{"kind": "baseline", "id": f"seat-{seat}", "name": "calling-station"}
                 for seat in range(6)]
        with patch("evopoker.engine._call_policy", side_effect=_limp_then_check):
            result = play_table(seats, 1, Climate(table_size=6), seed=202)
            empty = play_table(seats, 0, Climate(table_size=6), seed=202)

        self.assertEqual(result.stats[3]["open_limp"], 1.0)
        self.assertEqual(result.stats[4]["overlimp"], 1.0)
        self.assertEqual(result.stats[2]["open_limp_hands"], 0)
        self.assertEqual(empty.stats[0]["open_limp"], 0.0)
        self.assertEqual(empty.stats[0]["overlimp_hands"], 0)

    def test_benchmark_carries_limp_counts_into_opponent_profiles(self):
        policies = []

        class TrackingPolicy:
            def __init__(self, role, seat_id):
                self.role = role
                self.seat_id = seat_id
                self.observations = []
                policies.append(self)

            def set_opponent_stats(self, stats):
                self.observations.append(stats)

            def observe_result(self, _net_bb):
                pass

        def build_policy(spec, seat_id):
            return TrackingPolicy(spec["kind"], seat_id)

        def fake_play_hand(seated_policies, seat_ids, stack_bb, button, seed):
            stats = []
            for seat in range(len(seated_policies)):
                row = {
                    "hands": 1, "vpip_hands": 0, "pfr_hands": 0,
                    "bets": 0, "raises": 0, "calls": 0,
                    "folds_to_bet": 0, "faced_bet": 0,
                    "saw_flop": 0, "showdowns": 0, "showdown_wins": 0,
                    "bb_won_showdown": 0.0,
                    "open_limp_hands": int(button == 0 and seat == 1),
                    "overlimp_hands": 0,
                }
                stats.append(row)
            return [0.0] * len(seated_policies), stats

        candidate = {"kind": "genome", "id": "candidate"}
        opponent = {"kind": "baseline", "id": "limper", "name": "limper"}
        with patch("evopoker.benchmark._as_policy", side_effect=build_policy), \
                patch("evopoker.benchmark.play_hand", side_effect=fake_play_hand):
            run_benchmark(candidate, [opponent], 2, "limp-profile-test",
                          workers=1, session_hands=2)

        observed = [stats["seat-1"].get("open_limp", 0.0)
                    for policy in policies if policy.role == "genome"
                    for stats in policy.observations if "seat-1" in stats]
        self.assertIn(1.0, observed)


if __name__ == "__main__":
    unittest.main()
