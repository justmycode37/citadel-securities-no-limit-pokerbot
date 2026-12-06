import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evopoker.baselines import BASELINE_NAMES, BaselinePolicy, REFERENCE_GENES
from evopoker.benchmark import (
    BENCHMARK_TABLE_SIZE,
    CHAMPION_PLAYOFF_FINALISTS,
    CHAMPION_PLAYOFF_STAGE1_DEAL_SETS,
    CHAMPION_PLAYOFF_STAGE2_DEAL_SETS,
    CHAMPION_PLAYOFF_STAGE3_DEAL_SETS,
    MIXED_TABLE_OPPONENT_COUNT,
    run_mixed_table_benchmark,
)
from evopoker.policy import GenomePolicy
from evopoker.poker_cli import MAX_HELD_OUT_FOSSILS, _load_founders, champion_main


class ChampionPlayoffTests(unittest.TestCase):
    def test_mixed_table_benchmark_rotates_candidate_through_each_seat(self):
        candidate = {"kind": "genome", "id": "candidate", "phenotype": dict(REFERENCE_GENES)}
        opponents = [{"kind": "baseline", "id": name, "name": name}
                     for name in ("tag", "lag", "maniac", "limp-punisher")]
        calls = []

        def fake_play_hand(policies, ids, stack_bb, button, seed):
            candidate_seat = next(index for index, policy in enumerate(policies)
                                  if isinstance(policy, GenomePolicy))
            seat_names = tuple(policy.name if isinstance(policy, BaselinePolicy)
                               else "candidate" for policy in policies)
            left = policies[(candidate_seat - 1) % len(policies)].name
            right = policies[(candidate_seat + 1) % len(policies)].name
            calls.append((candidate_seat, button, seed, seat_names,
                          frozenset((left, right))))
            net = [-0.5] * len(policies)
            net[candidate_seat] = 2.0
            fields = ("hands", "vpip_hands", "pfr_hands", "bets", "raises", "calls",
                      "folds_to_bet", "faced_bet", "saw_flop", "showdowns",
                      "showdown_wins", "bb_won_showdown")
            stats = [{key: 0 for key in fields} for _ in policies]
            return net, stats

        with patch("evopoker.benchmark.play_hand", side_effect=fake_play_hand):
            result = run_mixed_table_benchmark(candidate, opponents, 4,
                                               "mixed-test", workers=1,
                                               session_hands=4)
        self.assertEqual(result["table_size"], 5)
        self.assertEqual(result["deals"], 4)
        self.assertEqual(result["bb_per_100"], 200.0)
        self.assertEqual([seat for seat, _button, _seed, _names, _neighbors in calls[:5]],
                         list(range(5)))
        self.assertEqual(calls[0][2], calls[1][2])
        seat_counts = Counter((name, seat)
                              for _candidate_seat, _button, _seed, names, _neighbors in calls
                              for seat, name in enumerate(names) if name != "candidate")
        for name in ("tag", "lag", "maniac", "limp-punisher"):
            self.assertEqual({seat_counts[name, seat] for seat in range(5)}, {4})
        neighbor_counts = Counter(neighbors for *_prefix, neighbors in calls)
        self.assertEqual(set(neighbor_counts.values()), {5})

    def test_two_run_playoff_uses_shared_stages_and_separate_final_panels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a, run_b, output, founders = (root / name for name in
                                               ("run-a", "run-b", "output", "founders"))
            for run, seed, fossil_id in ((run_a, 101, "alpha"), (run_b, 202, "beta")):
                run.mkdir()
                (run / "run.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
                (run / "fossils.jsonl").write_text(json.dumps({
                    "id": fossil_id, "generation": 50, "hands": 1000,
                    "shrunk_score": 1.0, "phenotype": dict(REFERENCE_GENES),
                }) + "\n", encoding="utf-8")
            founders.mkdir()
            (founders / "duplicates.json").write_text(json.dumps({"founders": [
                {"name": "same-name", "phenotype": dict(REFERENCE_GENES)},
                {"name": "same-name", "phenotype": dict(REFERENCE_GENES, pf_open_early=0.7)},
            ]}), encoding="utf-8")

            calls = []

            def fake_benchmark(candidate, opponents, deals, domain, workers, session_hands):
                calls.append((candidate["id"], tuple(row.get("benchmark_group", row["name"])
                                                       for row in opponents),
                              deals, domain, workers, session_hands))
                score = 10.0 if candidate["id"].startswith("B/") and domain == "playoff-stage2-v1" else 1.0
                return {"bb_per_100": score, "ci95": None, "deals": deals,
                        "sessions": 1, "win_rate": 0.5, "by_opponent_group": {
                            group: {"bb_per_100": score, "ci95": None,
                                    "win_rate": 0.5}
                            for group in calls[-1][1]}}

            def fake_mixed(candidate, opponents, deals, domain, workers, session_hands):
                return {"bb_per_100": 2.0, "ci95": None, "deals": deals,
                        "sessions": 1, "win_rate": 0.6,
                        "opponent_group": "mixed / tag + lag + maniac + limp-punisher"}

            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    patch("evopoker.poker_cli.run_mixed_table_benchmark",
                          side_effect=fake_mixed), redirect_stdout(io.StringIO()):
                self.assertEqual(champion_main([
                    "--runs", str(run_a), str(run_b), "--out", str(output),
                    "--pool-size", "1", "--stage2-finalists", "2",
                    "--stage1-deal-sets", "2", "--stage2-deal-sets", "3",
                    "--stage3-deal-sets", "4", "--stage1-session-hands", "1",
                    "--stage2-session-hands", "1", "--stage3-session-hands", "1",
                    "--workers", "1", "--founders-dir", str(founders),
                ]), 0)

            report = json.loads((output / "champion.json").read_text(encoding="utf-8"))
            self.assertEqual(report["selected_id"], "B/beta")
            self.assertEqual(report["seed_domains"], {
                "stage1": "playoff-stage1-v1", "stage2": "playoff-stage2-v1",
                "stage3": "playoff-stage3-v1"})
            self.assertEqual(report["stage3"]["candidate_id"], "B/beta")
            self.assertEqual(report["opposite_run_fossil_count"], 1)
            self.assertEqual(report["common_founder_count"], 2)
            self.assertEqual(report["common_opponent_count"], len(BASELINE_NAMES) + 2)
            stage1_calls = [row for row in calls if row[3] == "playoff-stage1-v1"]
            stage2_calls = [row for row in calls if row[3] == "playoff-stage2-v1"]
            self.assertEqual(len(stage1_calls), 2)
            self.assertEqual(len(stage2_calls), 2)
            self.assertEqual(stage1_calls[0][1], stage1_calls[1][1])
            self.assertEqual(stage1_calls[0][1], stage2_calls[0][1])
            markdown = (output / "champion.md").read_text(encoding="utf-8")
            self.assertIn("common baseline and founder matchups", markdown)
            self.assertIn("Aggregate:", markdown)
            self.assertIn("opposite-run held-out fossils", markdown)
            self.assertIn("aggressive mixed table", markdown)

    def test_default_playoff_hand_budget_is_about_1_2_million(self):
        founder_count = len(_load_founders(Path(__file__).parents[1] / "founders"))
        baseline_and_founders = len(BASELINE_NAMES) + founder_count
        stage2 = CHAMPION_PLAYOFF_FINALISTS * CHAMPION_PLAYOFF_STAGE2_DEAL_SETS * BENCHMARK_TABLE_SIZE * baseline_and_founders
        stage3_common = CHAMPION_PLAYOFF_STAGE3_DEAL_SETS * BENCHMARK_TABLE_SIZE * baseline_and_founders
        stage3_heldout = CHAMPION_PLAYOFF_STAGE3_DEAL_SETS * BENCHMARK_TABLE_SIZE * MAX_HELD_OUT_FOSSILS
        stage3_mixed = CHAMPION_PLAYOFF_STAGE3_DEAL_SETS * (MIXED_TABLE_OPPONENT_COUNT + 1)
        # The real default uses 24 candidates in each of its two run pools.
        stage1 = (24 * 2) * CHAMPION_PLAYOFF_STAGE1_DEAL_SETS * BENCHMARK_TABLE_SIZE * baseline_and_founders
        total = stage1 + stage2 + stage3_common + stage3_heldout + stage3_mixed
        self.assertGreater(total, 1_200_000)
        self.assertLess(total, 1_230_000)
        self.assertGreater(total / 250 / 60, 80)
        self.assertLess(total / 250 / 60, 85)

    def test_mode_specific_flags_are_rejected(self):
        cases = (
            ["--runs", "run-a", "run-b"],
            ["--runs", "run-a", "run-b", "--out", "report", "--shortlist", "1"],
            ["--run", "run-a", "--other-run", "run-b", "--stage1-deal-sets", "1"],
        )
        for argv in cases:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    champion_main(argv)
                self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
