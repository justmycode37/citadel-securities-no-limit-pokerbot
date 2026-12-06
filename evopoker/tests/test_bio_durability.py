from __future__ import annotations

import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evopoker.__main__ import main
from evopoker.biology.genetics import LIFE_HISTORY_GENES, NEUTRAL_GENES, STRATEGY_GENES
from evopoker.playground import _RunLock, evolve, resume_run
import evopoker.playground as playground
from evopoker.report import build_report
from evopoker.tests.test_bio_arena import fake_play_table


def config(generations):
    return {
        "seed": 1234, "generations": generations,
        "population": {"demes": 1, "capacity": 10},
        "demes": [{"name": "test", "founder_authors": []}],
        "climate": {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 5},
        "biology": {"load_loci": 3, "base_mutation_rate": 0.0001, "hybrid_incompatibility": 3.0},
        "ecology": {"hands_per_table": 3, "selection_enabled": True, "selection_strength": 0.04, "adult_survival": 0.8, "senescence": 0.02, "max_age": 8, "fecundity_strength": 0.5, "baseline_table_fraction": 0.0, "baseline_zoo": [], "cross_deme_visitor_rate": 0.0},
        "migration": {"model": "island", "rate": 0.0},
        "runtime": {"workers": 1}, "fossil_count": 2, "events": {},
    }


class DurabilityTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_and_repeated_seed_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uninterrupted = evolve(config(4), root / "full", play_table=fake_play_table)
            partial = evolve(config(2), root / "partial", play_table=fake_play_table)
            resume_run(partial, generations=4, play_table=fake_play_table)
            repeated = evolve(config(4), root / "repeat", play_table=fake_play_table)
            for filename in ("metrics.jsonl", "events.jsonl", "lineage.jsonl", "fossils.jsonl"):
                expected = (uninterrupted / filename).read_bytes()
                self.assertEqual((partial / filename).read_bytes(), expected, filename)
                self.assertEqual((repeated / filename).read_bytes(), expected, filename)

    def test_report_is_single_file_and_contains_expected_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = evolve(config(2), Path(tmp) / "report-run", play_table=fake_play_table)
            report = build_report(run)
            body = report.read_text(encoding="utf-8")
            self.assertIn("Heterozygosity and neutral drift expectation", body)
            self.assertIn("Allele-frequency streams", body)
            self.assertIn("Ancestry fractions", body)
            self.assertIn("Ancestry fractions are the lineage measure", body)
            self.assertNotIn("Founder lineage records:", body)
            self.assertIn("Species births", body)
            self.assertIn("Event timeline", body)
            self.assertIn("Hall of fame", body)
            self.assertEqual(list(report.parent.glob("*.html")), [report])
            event_rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
            self.assertTrue(any(row["event"] == "speciation" for row in event_rows))

    def test_resume_requires_provenance_and_lock_uses_descriptor_exclusivity(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
                resume_run(missing)
            self.assertFalse(missing.exists())

            directory = Path(tmp) / "unknown"
            directory.mkdir()
            metrics_path = directory / "metrics.jsonl"
            metrics_path.write_text("uncommitted output\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "valid run.json is required"):
                resume_run(directory, play_table=fake_play_table)
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), "uncommitted output\n")
            self.assertFalse((directory / "run.json").exists())

            (directory / "run.json").write_text("{bad json", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
                resume_run(directory, play_table=fake_play_table)
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), "uncommitted output\n")

            (directory / "run.json").write_text(
                json.dumps({"format": 2, "seed": 1234, "config": config(1)}), encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "checkpoint.pkl is missing"):
                resume_run(directory, play_table=fake_play_table)
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), "uncommitted output\n")

            lock_dir = Path(tmp) / "lock"
            lock_dir.mkdir()
            lock_path = lock_dir / "run.lock"
            lock_path.write_text("99999999\n", encoding="ascii")  # stale PID text is informational only
            with _RunLock(lock_dir):
                with self.assertRaisesRegex(RuntimeError, "locked by another writer"):
                    with _RunLock(lock_dir):
                        pass
                lock_path.write_text("", encoding="ascii")
                with self.assertRaisesRegex(RuntimeError, "locked by another writer"):
                    with _RunLock(lock_dir):
                        pass
            with _RunLock(lock_dir):  # unlocked stale or empty lock file is reusable
                self.assertEqual(lock_path.read_text(encoding="ascii").strip(), str(os.getpid()))

    def test_old_checkpoint_format_is_rejected_without_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "old-format"
            directory.mkdir()
            (directory / "run.json").write_text(
                json.dumps({"format": 1, "seed": 1, "config": {}}), encoding="utf-8",
            )
            checkpoint_path = directory / "checkpoint.pkl"
            with checkpoint_path.open("wb") as stream:
                pickle.dump({"version": 1}, stream)
            metrics_path = directory / "metrics.jsonl"
            metrics_path.write_text("keep this output\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "format 2 is required.*hands_history/ancestry"):
                resume_run(directory)
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), "keep this output\n")

    def test_migration_transfers_are_persisted_and_respect_closed_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            migration_config = config(1)
            migration_config["population"] = {"demes": 3, "capacity": 6}
            migration_config["demes"] = [
                {"name": f"deme-{index}", "founder_authors": []} for index in range(3)
            ]
            migration_config["migration"] = {"model": "stepping_stone", "rate": 1.0}
            migration_config["events"] = {
                "continental_drift": {"probability": 1.0, "parameters": {"edge": [0, 1], "duration": 1}}
            }
            run = evolve(migration_config, Path(tmp) / "migration", play_table=fake_play_table)
            events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
            transfers = [row for row in events if row["event"] == "migration"]
            self.assertGreater(len(transfers), 0)
            self.assertTrue(all((row["parameters"]["from"], row["parameters"]["to"]) not in {(0, 1), (1, 0)} for row in transfers))
            self.assertTrue(all(row["parameters"]["individual"] for row in transfers))
            metric = json.loads((run / "metrics.jsonl").read_text().splitlines()[0])
            self.assertEqual(metric["migration_count"], len(transfers))

    def test_fossils_split_strategy_life_history_neutral_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            fossil_config = config(2)
            fossil_config["ecology"].update({"hands_per_table": 100, "tables_per_individual_per_season": 3})
            run = evolve(fossil_config, Path(tmp) / "fossils", play_table=fake_play_table)
            fossils = [json.loads(line) for line in (run / "fossils.jsonl").read_text().splitlines()]
            self.assertTrue(fossils)
            fossil = fossils[0]
            self.assertGreaterEqual(fossil["hands"], 600)
            self.assertIn("shrunk_score", fossil)
            self.assertEqual(set(fossil["phenotype"]), set(STRATEGY_GENES))
            self.assertEqual(set(fossil["life_history"]), set(LIFE_HISTORY_GENES))
            self.assertEqual(set(fossil["neutral"]), set(NEUTRAL_GENES))
            self.assertIn("lh_selfing", fossil["life_history"])
            self.assertIn("neutral_a", fossil["neutral"])
            self.assertIn("load_noise", fossil)
            self.assertIn("multi_season_energy_stats", fossil)

    def test_two_worker_pool_is_closed_after_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            evolve(config(1), Path(tmp) / "workers", workers=2, play_table=fake_play_table)
        self.assertIsNone(playground._EXECUTOR)

    def test_champion_command_forwards_arguments_lazily(self):
        with patch("evopoker.poker_cli.champion_main", return_value=3, create=True) as champion:
            result = main(["champion", "--run", "run-a", "--shortlist", "2", "--other-run", "run-b"])
        self.assertEqual(result, 3)
        champion.assert_called_once_with(["--run", "run-a", "--shortlist", "2", "--other-run", "run-b"])


if __name__ == "__main__":
    unittest.main()
