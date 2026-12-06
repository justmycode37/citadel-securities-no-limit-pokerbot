import unittest
import json
import io
import tempfile
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout

from evopoker.benchmark import (DEFAULT_DEAL_SETS, MIN_CI_SESSIONS, SESSION_HANDS,
                                _summary, run_benchmark)
from evopoker.baselines import REFERENCE_GENES
from evopoker.poker_cli import (_candidate_from_run, _load_fossils,
                                _require_different_runs, _shortlist_score,
                                bench_main, champion_main)


class BenchmarkTests(unittest.TestCase):
    def test_duplicate_benchmark_is_deterministic_and_grouped(self):
        candidate = {"kind": "genome", "id": "tag", "phenotype": dict(REFERENCE_GENES)}
        opponents = [
            {"kind": "baseline", "id": "random", "name": "random-legal"},
            {"kind": "baseline", "id": "station", "name": "calling-station"},
        ]
        first = run_benchmark(candidate, opponents, 2, "unit-test-domain", workers=1)
        second = run_benchmark(candidate, opponents, 2, "unit-test-domain", workers=1)
        self.assertEqual(first, second)
        self.assertEqual(set(first["by_opponent_group"]), {"random-legal", "calling-station"})
        self.assertEqual(first["deals"], 2)
        self.assertEqual(first["table_size"], 6)
        self.assertEqual(first["sessions"], 1)
        self.assertEqual(first["session_hands"], 50)
        self.assertIsNone(first["ci95"])
        self.assertEqual(first["ci95_status"], "unavailable_fewer_than_8_sessions")
        single = run_benchmark(candidate, opponents, 1, "single-set-domain", workers=1)
        self.assertIsNone(single["ci95"])
        self.assertEqual(single["ci95_status"], "unavailable_fewer_than_8_sessions")

    def test_benchmark_ci_uses_sessions_and_default_has_enough_sessions(self):
        self.assertEqual(DEFAULT_DEAL_SETS // SESSION_HANDS, 40)
        too_few = _summary([0.1] * (MIN_CI_SESSIONS - 1), 350)
        enough = _summary([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8], 400)
        self.assertIsNone(too_few["ci95"])
        self.assertEqual(too_few["sessions"], 7)
        self.assertEqual(enough["sessions"], 8)
        self.assertEqual(enough["ci95_status"], "estimated")
        self.assertIsNotNone(enough["ci95"])

    def test_fossil_jsonl_projection_and_candidate_selectors(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            rows = [
                {"id": "ind-1", "multi_season_energy": 3.5,
                 "phenotype": {**REFERENCE_GENES, "lh_mutation_rate": 0.8}, "load_noise": 0.2},
                {"id": "ind-2", "multi_season_energy": 9.0,
                 "phenotype": {**REFERENCE_GENES, "neutral_a": 0.4}},
            ]
            (run / "fossils.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            by_id = _candidate_from_run(run, individual_id="ind-1")
            by_row = _candidate_from_run(run, fossil_row=0)
            best = _candidate_from_run(run)
            fossils = _load_fossils(run)
            self.assertEqual(by_id["id"], "fossil:ind-1")
            self.assertEqual(by_id["load_noise"], 0.2)
            self.assertEqual(by_row["phenotype"], dict(REFERENCE_GENES))
            self.assertEqual(best["id"], "fossil:ind-2")
            self.assertEqual(len(fossils), 2)
            self.assertEqual(set(fossils[0]["phenotype"]), set(REFERENCE_GENES))
            self.assertTrue(fossils[0]["benchmark_group"].startswith("held-out / other-run"))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(bench_main(["--run", str(run), "--id", "ind-1",
                                             "--opponents", "zoo", "--deal-sets", "1"]), 0)

            individual_row = {"id": "wrapped", "individual": {"phenotype": dict(REFERENCE_GENES)}}
            wrapped_json = run / "wrapped.json"
            wrapped_json.write_text(json.dumps(individual_row), encoding="utf-8")
            wrapped_jsonl = run / "wrapped.jsonl"
            wrapped_jsonl.write_text(json.dumps(individual_row) + "\n", encoding="utf-8")
            self.assertEqual(len(_load_fossils(wrapped_json)), 1)
            self.assertEqual(len(_load_fossils(wrapped_jsonl)), 1)

    def test_other_run_compares_resolved_fossil_files_and_run_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary) / "run"
            run.mkdir()
            (run / "fossils.jsonl").write_text(json.dumps({
                "id": "candidate", "phenotype": dict(REFERENCE_GENES)}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different run"):
                _require_different_runs(run, run / "fossils.jsonl")

            other = Path(temporary) / "other"
            other.mkdir()
            (run / "run.json").write_text(json.dumps({"seed": 41}), encoding="utf-8")
            (other / "run.json").write_text(json.dumps({"seed": 41}), encoding="utf-8")
            (other / "fossils.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different run seed"):
                _require_different_runs(run, other)

            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench_main(["--run", str(run), "--other-run", str(run / "fossils.jsonl"),
                            "--deal-sets", "1"])

    def test_shortlist_prefers_shrunk_score_and_requires_minimum_hands(self):
        genes = dict(REFERENCE_GENES)
        self.assertEqual(_shortlist_score({"hands": 600, "shrunk_score": 4.0}),
                         (4.0, "shrunk_score"))
        self.assertEqual(_shortlist_score({"hands": 600, "bb_per_100": 3.5}),
                         (3.5, "bb_per_100"))
        self.assertIsNone(_shortlist_score({"hands": 599, "shrunk_score": 100.0}))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate-run"
            other_run = root / "other-run"
            candidate_run.mkdir()
            other_run.mkdir()
            (candidate_run / "run.json").write_text(json.dumps({"seed": 101}), encoding="utf-8")
            (other_run / "run.json").write_text(json.dumps({"seed": 202}), encoding="utf-8")
            rows = [
                {"id": "energy-champ", "multi_season_energy": 100.0,
                 "shrunk_score": 2.0, "hands": 1000, "phenotype": genes},
                {"id": "shrunk-champ", "multi_season_energy": 5.0,
                 "shrunk_score": 8.0, "hands": 1000, "phenotype": genes},
                {"id": "underplayed", "multi_season_energy": 1000.0,
                 "shrunk_score": 1000.0, "hands": 599, "phenotype": genes},
            ]
            (candidate_run / "fossils.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            (other_run / "fossils.jsonl").write_text(json.dumps({
                "id": "other-1", "phenotype": genes}) + "\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(champion_main(["--run", str(candidate_run),
                                                "--other-run", str(other_run),
                                                "--shortlist", "1", "--deal-sets", "1"]), 0)
            champion = json.loads((candidate_run / "champion.json").read_text(encoding="utf-8"))
            self.assertEqual([row["id"] for row in champion["shortlist"]], ["shrunk-champ"])
            self.assertEqual(champion["shortlist"][0]["fitness_score_source"], "shrunk_score")

    def test_champion_shortlists_then_writes_separate_final_estimate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate-run"
            other_run = root / "other-run"
            candidate_run.mkdir()
            other_run.mkdir()
            (candidate_run / "run.json").write_text(json.dumps({"seed": 303}), encoding="utf-8")
            (other_run / "run.json").write_text(json.dumps({"seed": 404}), encoding="utf-8")
            record = {"id": "ind-1", "multi_season_energy": 4.5,
                      "shrunk_score": 4.5, "hands": 1000,
                      "phenotype": {**REFERENCE_GENES, "lh_mutation_rate": 0.3}}
            (candidate_run / "fossils.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
            (other_run / "fossils.jsonl").write_text(json.dumps({
                "id": "other-1", "multi_season_energy": 1.0, "hands": 1000,
                "phenotype": dict(REFERENCE_GENES)}) + "\n", encoding="utf-8")
            result = champion_main(["--run", str(candidate_run), "--other-run", str(other_run),
                                    "--shortlist", "1", "--deal-sets", "1"])
            self.assertEqual(result, 0)
            champion = json.loads((candidate_run / "champion.json").read_text(encoding="utf-8"))
            markdown = (candidate_run / "champion.md").read_text(encoding="utf-8")
            self.assertEqual(champion["selected_id"], "ind-1")
            self.assertEqual(champion["shortlist_seed_domain"], "shortlist-v1")
            self.assertEqual(champion["final_seed_domain"], "final-v1")
            self.assertIn("shortlist-v1", markdown)
            self.assertIn("final-v1", markdown)


if __name__ == "__main__":
    unittest.main()
