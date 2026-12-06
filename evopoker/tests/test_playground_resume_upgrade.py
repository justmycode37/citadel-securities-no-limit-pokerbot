from __future__ import annotations

import json
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evopoker.biology.genetics import Individual, initialize_kinship_matrix, random_genome
from evopoker.biology.metrics import snapshot_metrics
from evopoker.playground import (
    CODE_VERSION, _continue_generations, _upgrade_individual_schema, evolve, resume_run,
)
from evopoker.tests.test_bio_arena import fake_play_table


def _config(founders: Path, generations: int = 0) -> dict:
    founders.mkdir(parents=True, exist_ok=True)
    return {
        "seed": 1882, "generations": generations,
        "population": {"demes": 1, "capacity": 3},
        "demes": [{"name": "one", "founder_authors": []}],
        "founders": {"directory": str(founders)},
        "climate": {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 3},
        "biology": {"load_loci": 0, "base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
        "ecology": {"hands_per_table": 10, "tables_per_individual_per_season": 1,
                    "selection_enabled": False, "adult_survival": 0.9, "senescence": 0.0,
                    "max_age": 100, "baseline_table_fraction": 0.0, "baseline_zoo": [],
                    "cross_deme_visitor_rate": 0.0},
        "migration": {"rate": 0.0}, "runtime": {"workers": 1},
        "fossil_count": 1, "fossil_min_hands": 1, "events": {},
    }


class ResumeUpgradeTests(unittest.TestCase):
    def test_legacy_instance_fields_recover_birth_mode_and_kinship_from_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            rng = random.Random(1883)
            root = Individual("root", random_genome(rng, 0), birth_mode="founder")
            child = Individual(
                "child", random_genome(rng, 0), birth_generation=1,
                parents=("root", "root"), birth_mode="selfed", pedigree_inbreeding=0.125,
            )
            for name in ("birth_mode", "pedigree_inbreeding", "hands_history", "ancestry", "schema_version", "kinship"):
                delattr(child, name)
            (directory / "lineage.jsonl").write_text("\n".join([
                json.dumps({"id": "root", "parents": [None, None], "birth_generation": 0,
                            "birth_mode": "founder", "pedigree_inbreeding": 0.0}),
                json.dumps({"id": "child", "parents": ["root", "root"], "birth_generation": 1,
                            "birth_mode": "selfed", "pedigree_inbreeding": 0.125}),
            ]) + "\n", encoding="utf-8")
            checkpoint = {"population": [[child]], "founder_pool": [root]}

            _upgrade_individual_schema(checkpoint, directory)
            metrics = snapshot_metrics(
                [[child]], 1, [1], {},
                legacy_kinship_assumed_unrelated_count=checkpoint["legacy_kinship_assumed_unrelated_count"],
            )

            self.assertEqual(child.birth_mode, "selfed")
            self.assertAlmostEqual(child.pedigree_inbreeding, 0.5)
            self.assertEqual(metrics["pedigree_inbreeding_sample_count"], 1)
            self.assertEqual(metrics["legacy_kinship_assumed_unrelated_count"], 0)

    def test_missing_legacy_birth_mode_is_unknown_and_excluded_from_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            child = Individual(
                "orphan", random_genome(random.Random(1884), 0), birth_generation=1,
                parents=("missing-parent", "missing-parent"), birth_mode="selfed",
            )
            del child.birth_mode
            checkpoint = {"population": [[child]], "founder_pool": []}

            _upgrade_individual_schema(checkpoint, directory)
            metrics = snapshot_metrics(
                [[child]], 1, [1], {},
                legacy_kinship_assumed_unrelated_count=checkpoint["legacy_kinship_assumed_unrelated_count"],
            )

            self.assertEqual(child.birth_mode, "unknown")
            self.assertEqual(metrics["pedigree_inbreeding_sample_count"], 0)
            self.assertGreater(metrics["legacy_kinship_assumed_unrelated_count"], 0)

    def test_resume_logs_one_upgrade_and_recovers_metadata_without_losing_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            checkpoint.pop("code_version")
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
            (run / "run.json").write_text(json.dumps({"seed": 1882, "damaged": True}), encoding="utf-8")

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)
            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            upgrade_rows = [event for event in events if event.get("event") == "code_upgrade"]
            with (run / "checkpoint.pkl").open("rb") as stream:
                upgraded = pickle.load(stream)
            metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(len(upgrade_rows), 1)
            self.assertEqual(upgrade_rows[0]["from_version"], "6aeae03")
            self.assertEqual(upgrade_rows[0]["to_version"], CODE_VERSION)
            self.assertEqual(upgraded["code_version"], CODE_VERSION)
            self.assertEqual(metadata["seed"], 1882)

    def test_readable_conflicting_seed_is_rejected_during_metadata_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            (run / "run.json").write_text(json.dumps({"seed": 999, "damaged": True}), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "readable run.json seed conflicts"):
                resume_run(run, generations=0, workers=1, play_table=fake_play_table)

    def test_new_fossils_include_seed_and_stable_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root / "founders", generations=1)
            run = evolve(config, root / "run", workers=1, play_table=fake_play_table)
            resume_run(run, generations=2, workers=1, play_table=fake_play_table)
            fossils = [json.loads(line) for line in (run / "fossils.jsonl").read_text(encoding="utf-8").splitlines()]
            metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))

            self.assertTrue(fossils)
            self.assertTrue(all(record["run_seed"] == config["seed"] for record in fossils))
            self.assertTrue(all(record["run_id"] == metadata["run_id"] for record in fossils))

    def test_checkpoint_and_metadata_run_id_conflicts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _config(root / "founders")
            run_a = evolve(config, root / "run-a", play_table=fake_play_table)
            run_b = evolve(config, root / "run-b", play_table=fake_play_table)
            checkpoint_a = run_a / "checkpoint.pkl"
            checkpoint_b = run_b / "checkpoint.pkl"
            with checkpoint_b.open("rb") as stream:
                other_checkpoint = pickle.load(stream)
            with checkpoint_a.open("wb") as stream:
                pickle.dump(other_checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)

            with self.assertRaisesRegex(RuntimeError, "run_id does not match checkpoint provenance"):
                resume_run(run_a, generations=0, workers=1, play_table=fake_play_table)

    def test_future_individual_schema_is_not_downgraded_during_upgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            checkpoint["population"][0][0].schema_version = 3
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)

            with self.assertRaisesRegex(RuntimeError, "unsupported individual instance schema"):
                resume_run(run, generations=0, workers=1, play_table=fake_play_table)

    def test_uncommitted_lineage_is_truncated_before_schema_backfill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            individual = checkpoint["population"][0][0]
            identifier = individual.id
            del individual.birth_mode
            uncommitted = {"id": identifier, "birth_mode": "sexual", "birth_generation": 1,
                           "parents": ["not-a-parent", "not-a-parent"]}
            with (run / "lineage.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(uncommitted) + "\n")
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with checkpoint_path.open("rb") as stream:
                upgraded = pickle.load(stream)
            recovered = next(item for item in upgraded["population"][0] if item.id == identifier)
            self.assertEqual(recovered.birth_mode, "founder")

    def test_species_lost_during_previous_reproduction_is_logged_from_census(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            individual = Individual(
                "survivor", random_genome(random.Random(1885), 0),
                age=2, species="sp00000000",
            )
            population = [[individual]]
            config = {
                "generations": 2, "runtime": {"workers": 1},
                "climate": {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 3},
                "ecology": {"selection_enabled": False}, "biology": {},
                "migration": {}, "events": {}, "fossil_count": 0,
            }
            checkpoint = {
                "config": config, "population": population, "capacities": [1],
                "rng_state": random.Random(1886).getstate(), "next_id": 0,
                "next_generation": 1, "runtime": {}, "previous_neutral_het": None,
                "baseline_neutral_het": None, "neutral_het_history": [],
                "neutral_het_history_by_deme": [],
                "species_labels": ["sp00000000", "sp00000001", "founder"],
                "next_species_label": 2, "seed": 1882, "run_id": "species-test",
                "kinship": initialize_kinship_matrix([individual]),
                "legacy_kinship_assumed_unrelated_count": 0,
            }

            def detect_current_species(individuals, *args, **kwargs):
                for item in individuals:
                    item.species = "sp00000000"
                return {
                    "groups": [individuals], "species_count": 1,
                    "species_labels": ["sp00000000"],
                }

            with patch("evopoker.playground.apply_events", return_value=(
                {}, config["climate"], [1], 1.0, set(), [],
            )), patch("evopoker.playground.play_season", return_value={}), \
                patch("evopoker.playground.detect_species", side_effect=detect_current_species), \
                patch("evopoker.playground.reproduce_generation", return_value=(population, 0, [])), \
                patch("evopoker.playground.migrate", return_value=[]):
                _continue_generations(checkpoint, directory, None, 1)

            events = [json.loads(line) for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            extinctions = [event for event in events if event.get("event") == "species_extinction"]
            self.assertEqual([event["parameters"]["species"] for event in extinctions], ["sp00000001"])


if __name__ == "__main__":
    unittest.main()
