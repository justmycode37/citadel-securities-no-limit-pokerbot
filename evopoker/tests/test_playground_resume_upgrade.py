from __future__ import annotations

import json
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evopoker.biology.genetics import (
    Individual, clone_individual, initialize_kinship_matrix, make_offspring,
    random_genome,
)
from evopoker.biology.metrics import snapshot_metrics
from evopoker.playground import (
    CODE_VERSION, PREVIOUS_CODE_VERSION, _apply_resume_config_defaults, _backfill_score_history_provenance,
    _align_ranking_provenance, _continue_generations, _effective_fitness_settings,
    _duplicate_fossil_min_hands, _policy_code_version, _upgrade_individual_schema,
    evolve, resume_run,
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
    def test_policy_version_is_captured_once_and_fitness_settings_include_all_inputs(self):
        loaded_policy_version = _policy_code_version()
        with patch.object(Path, "read_bytes", side_effect=AssertionError("policy file reread after import")):
            self.assertEqual(_policy_code_version(), loaded_policy_version)

        settings = _effective_fitness_settings({
            "selection_enabled": True, "selection_strength": 0.31,
            "selection_noise_sd_per_200_hands": 37.0,
            "duplicate_noise_floor_sd_per_200_hands": 11.0,
            "duplicate_selection_noise_fallback_sd_per_200_hands": 23.0,
        })
        self.assertIs(settings["selection_enabled"], True)
        self.assertEqual(settings["selection_strength"], 0.31)
        self.assertEqual(settings["selection_noise_sd_per_200_hands"], 37.0)
        self.assertEqual(settings["duplicate_noise_floor_sd_per_200_hands"], 11.0)
        self.assertEqual(settings["duplicate_selection_noise_fallback_sd_per_200_hands"], 23.0)
        self.assertEqual(settings["within_deme_fitness_weight"], 0.15)
        self.assertEqual(settings["duplicate_fitness_weight"], 0.85)
        self.assertEqual(settings["pollen_discount"], 0.5)
        neutral_settings = _effective_fitness_settings(
            {"selection_enabled": False}, biology={"pollen_discount": 0.8},
        )
        self.assertEqual(neutral_settings["pollen_discount"], 0.0)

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

    def test_legacy_founder_copies_replay_to_template_self_kinship(self):
        from evopoker.biology.genetics import STRATEGY_GENES, founder_genome

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            template = Individual(
                "template", founder_genome({gene: 0.5 for gene in STRATEGY_GENES}, random.Random(1887), load_loci=0),
                birth_generation=0, founder="neon", birth_mode="founder",
            )
            first = Individual(
                "copy-a", json.loads(json.dumps(template.genome)), birth_generation=0,
                parents=(template.id, template.id), founder="neon", birth_mode="founder",
            )
            second = Individual(
                "copy-b", json.loads(json.dumps(template.genome)), birth_generation=0,
                parents=(template.id, template.id), founder="neon", birth_mode="founder",
            )
            lineage_rows = []
            for individual in (template, first, second):
                record = {
                    "id": individual.id, "parents": list(individual.parents),
                    "birth_generation": 0, "birth_mode": "founder",
                    "founder": individual.founder, "pedigree_inbreeding": 0.0,
                }
                lineage_rows.append(json.dumps(record))
            (directory / "lineage.jsonl").write_text("\n".join(lineage_rows) + "\n", encoding="utf-8")
            stale_matrix = initialize_kinship_matrix([first, second])
            checkpoint = {
                "population": [[first, second]], "founder_pool": [template],
                "kinship": stale_matrix, "kinship_model_version": 1,
            }

            _upgrade_individual_schema(checkpoint, directory)

            self.assertEqual(first.founder_genome_origin, "template_copy")
            self.assertEqual(second.founder_template_id, template.id)
            self.assertAlmostEqual(checkpoint["kinship"][first.id][second.id], 1.0)
            self.assertAlmostEqual(checkpoint["kinship"][first.id][first.id], 1.0)
            self.assertEqual(checkpoint["legacy_kinship_assumed_unrelated_count"], 0)
            self.assertEqual(checkpoint["kinship_model_version"], 3)

    def test_legacy_kinship_replay_uses_dead_template_copies_for_living_descendants(self):
        from evopoker.biology.genetics import STRATEGY_GENES, founder_genome

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            template = Individual(
                "template", founder_genome({gene: 0.5 for gene in STRATEGY_GENES}, random.Random(1888), load_loci=0),
                birth_generation=0, founder="neon", birth_mode="founder",
            )
            lineage = {
                "template": {"id": "template", "parents": [None, None], "birth_generation": 0,
                             "birth_mode": "founder", "founder": "neon", "pedigree_inbreeding": 0.0},
                "dead-a": {"id": "dead-a", "parents": ["template", "template"], "birth_generation": 0,
                           "birth_mode": "founder", "founder": "neon", "pedigree_inbreeding": 0.0},
                "dead-b": {"id": "dead-b", "parents": ["template", "template"], "birth_generation": 0,
                           "birth_mode": "founder", "founder": "neon", "pedigree_inbreeding": 0.0},
                "child": {"id": "child", "parents": ["dead-a", "dead-b"], "birth_generation": 1,
                          "birth_mode": "sexual", "founder": "neon", "pedigree_inbreeding": 0.0},
            }
            (directory / "lineage.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in lineage.values()), encoding="utf-8",
            )
            child = Individual(
                "child", random_genome(random.Random(1889), 0), birth_generation=1,
                parents=("dead-a", "dead-b"), founder="neon", birth_mode="sexual",
            )
            checkpoint = {"population": [[child]], "founder_pool": [template], "kinship_model_version": 1}

            upgraded_lineage = _upgrade_individual_schema(checkpoint, directory)

            self.assertEqual([item.id for item in checkpoint["population"][0]], ["child"])
            self.assertEqual(upgraded_lineage["dead-a"]["founder_genome_origin"], "template_copy")
            self.assertEqual(upgraded_lineage["dead-b"]["founder_template_id"], template.id)
            self.assertAlmostEqual(checkpoint["kinship"][child.id][template.id], 1.0)
            self.assertAlmostEqual(checkpoint["kinship"][child.id][child.id], 1.0)
            self.assertAlmostEqual(child.pedigree_inbreeding, 1.0)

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
            self.assertEqual(upgraded["config"]["biology"]["load_homozygous_selection_cost"], 0.04)
            self.assertEqual(upgraded["config"]["biology"]["load_heterozygous_dominance"], 0.1)
            self.assertEqual(upgraded["config"]["biology"]["pollen_discount"], 0.5)
            self.assertEqual(upgraded["config"]["ecology"]["duplicate_fitness_weight"], 0.85)
            self.assertEqual(upgraded["config"]["ecology"]["duplicate_panel_fossil_min_hands"], 1)
            self.assertEqual(metadata["effective_fitness_settings"]["load_homozygous_selection_cost"], 0.04)
            self.assertEqual(metadata["effective_fitness_settings"]["pollen_discount"], 0.0)
            self.assertEqual(upgrade_rows[0]["config_defaults_applied"]["ecology.duplicate_fitness_weight"]["to"], 0.85)
            self.assertEqual(upgrade_rows[0]["effective_fitness_settings"]["duplicate_fitness_weight"], 0.85)
            self.assertEqual(upgrade_rows[0]["config_defaults_applied"]["biology.pollen_discount"]["to"], 0.5)
            self.assertEqual(upgrade_rows[0]["effective_fitness_settings"]["pollen_discount"], 0.0)

    def test_interrupted_v9_upgrade_recovers_its_defaults_before_applying_v10(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            with (run / "checkpoint.pkl").open("rb") as stream:
                checkpoint = pickle.load(stream)
            v9_config = json.loads(json.dumps(metadata["config"]))
            _apply_resume_config_defaults(v9_config, target_code_version=PREVIOUS_CODE_VERSION)
            self.assertNotIn("pollen_discount", v9_config["biology"])
            checkpoint["config"] = v9_config
            checkpoint["code_version"] = PREVIOUS_CODE_VERSION
            with (run / "checkpoint.pkl").open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with (run / "checkpoint.pkl").open("rb") as stream:
                upgraded = pickle.load(stream)
            restored_metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            upgrades = [event for event in events if event.get("event") == "code_upgrade"]
            self.assertEqual(upgraded["code_version"], CODE_VERSION)
            self.assertEqual(upgraded["config"]["biology"]["pollen_discount"], 0.5)
            self.assertIs(upgraded["config"]["biology"]["selfing_fallback"], False)
            self.assertEqual(restored_metadata["effective_fitness_settings"]["pollen_discount"], 0.0)
            self.assertEqual(len(upgrades), 1)
            self.assertEqual(upgrades[0]["from_version"], PREVIOUS_CODE_VERSION)
            self.assertEqual(upgrades[0]["config_defaults_applied"]["biology.pollen_discount"]["to"], 0.5)

    def test_resume_recovers_if_config_migration_checkpoint_commit_precedes_run_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            checkpoint["code_version"] = "evopoker-centered-panel-kinship-river-v7"
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)

            with patch(
                "evopoker.playground._write_json_atomic",
                side_effect=OSError("interrupted metadata replace"),
            ):
                with self.assertRaisesRegex(OSError, "interrupted metadata replace"):
                    resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with checkpoint_path.open("rb") as stream:
                partially_upgraded = pickle.load(stream)
            self.assertEqual(partially_upgraded["code_version"], CODE_VERSION)
            self.assertEqual(partially_upgraded["config"]["biology"]["load_homozygous_selection_cost"], 0.04)
            old_metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertNotIn("load_homozygous_selection_cost", old_metadata["config"].get("biology", {}))

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            repaired_metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            event_rows = [
                json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                repaired_metadata["config"]["biology"]["load_homozygous_selection_cost"], 0.04,
            )
            self.assertEqual(sum(event.get("event") == "code_upgrade" for event in event_rows), 1)

    def test_resume_updates_old_default_weight_and_adds_limp_punisher(self):
        config = {
            "biology": {},
            "ecology": {
                "duplicate_fitness_weight": 0.65,
                "baseline_zoo": [
                    "random-legal", "calling-station", "nit", "maniac", "tag", "lag", "pot-odds",
                ],
            },
        }

        changes = _apply_resume_config_defaults(config)

        self.assertEqual(config["ecology"]["duplicate_fitness_weight"], 0.85)
        self.assertEqual(config["ecology"]["within_deme_fitness_weight"], 0.15)
        self.assertEqual(config["ecology"]["baseline_zoo"][-1], "limp-punisher")
        self.assertEqual(changes["ecology.baseline_zoo"]["to"][-1], "limp-punisher")
        self.assertEqual(config["biology"]["pollen_discount"], 0.5)
        self.assertIs(config["biology"]["selfing_fallback"], False)

    def test_v9_resume_adds_only_v10_defaults_and_recovers_without_rewriting_explicit_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seven_entry_zoo = [
                "random-legal", "calling-station", "nit", "maniac", "tag", "lag", "pot-odds",
            ]
            config = _config(root / "founders")
            config["biology"].update({
                "load_homozygous_selection_cost": 0.04,
                "load_heterozygous_dominance": 0.1,
            })
            config["ecology"].update({
                "baseline_zoo": seven_entry_zoo,
                "within_deme_fitness_weight": 0.35,
                "duplicate_fitness_weight": 0.65,
                "duplicate_panel_fossil_min_hands": 1,
            })
            run = evolve(config, root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            metadata_path = run / "run.json"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            v9_config = json.loads(json.dumps(checkpoint["config"]))
            v9_config["biology"].pop("pollen_discount", None)
            v9_config["biology"].pop("selfing_fallback", None)
            checkpoint["config"] = v9_config
            checkpoint["code_version"] = PREVIOUS_CODE_VERSION
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["config"] = json.loads(json.dumps(v9_config))
            metadata["effective_fitness_settings"].pop("pollen_discount", None)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            with patch(
                "evopoker.playground._write_json_atomic",
                side_effect=OSError("interrupted v10 metadata replace"),
            ):
                with self.assertRaisesRegex(OSError, "interrupted v10 metadata replace"):
                    resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with checkpoint_path.open("rb") as stream:
                partially_upgraded = pickle.load(stream)
            self.assertEqual(partially_upgraded["code_version"], CODE_VERSION)
            self.assertEqual(partially_upgraded["config_migration_from_version"], PREVIOUS_CODE_VERSION)
            self.assertEqual(partially_upgraded["config"]["ecology"]["within_deme_fitness_weight"], 0.35)
            self.assertEqual(partially_upgraded["config"]["ecology"]["duplicate_fitness_weight"], 0.65)
            self.assertEqual(partially_upgraded["config"]["ecology"]["baseline_zoo"], seven_entry_zoo)
            upgrade = next(
                row for row in (json.loads(line) for line in (run / "events.jsonl").read_text().splitlines())
                if row.get("event") == "code_upgrade"
            )
            self.assertEqual(set(upgrade["config_defaults_applied"]), {
                "biology.pollen_discount", "biology.selfing_fallback",
            })

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with checkpoint_path.open("rb") as stream:
                upgraded = pickle.load(stream)
            restored_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(upgraded["config"]["biology"]["pollen_discount"], 0.5)
            self.assertIs(upgraded["config"]["biology"]["selfing_fallback"], False)
            self.assertEqual(upgraded["config"]["ecology"]["within_deme_fitness_weight"], 0.35)
            self.assertEqual(upgraded["config"]["ecology"]["duplicate_fitness_weight"], 0.65)
            self.assertEqual(upgraded["config"]["ecology"]["baseline_zoo"], seven_entry_zoo)
            self.assertEqual(restored_metadata["config"]["ecology"]["baseline_zoo"], seven_entry_zoo)
            event_rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
            self.assertEqual(sum(row.get("event") == "code_upgrade" for row in event_rows), 1)

    def test_pre_v9_resume_still_applies_v9_migration_then_v10_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seven_entry_zoo = [
                "random-legal", "calling-station", "nit", "maniac", "tag", "lag", "pot-odds",
            ]
            config = _config(root / "founders")
            config["ecology"].update({
                "baseline_zoo": seven_entry_zoo,
                "within_deme_fitness_weight": 0.35,
                "duplicate_fitness_weight": 0.65,
            })
            run = evolve(config, root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            checkpoint["code_version"] = "evopoker-v8-legacy"
            checkpoint["config"]["biology"].pop("pollen_discount", None)
            checkpoint["config"]["biology"].pop("selfing_fallback", None)
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
            metadata_path = run / "run.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["config"] = json.loads(json.dumps(checkpoint["config"]))
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with checkpoint_path.open("rb") as stream:
                upgraded = pickle.load(stream)
            ecology = upgraded["config"]["ecology"]
            biology = upgraded["config"]["biology"]
            self.assertEqual(ecology["within_deme_fitness_weight"], 0.15)
            self.assertEqual(ecology["duplicate_fitness_weight"], 0.85)
            self.assertEqual(ecology["baseline_zoo"], seven_entry_zoo + ["limp-punisher"])
            self.assertEqual(biology["load_homozygous_selection_cost"], 0.04)
            self.assertEqual(biology["load_heterozygous_dominance"], 0.1)
            self.assertEqual(biology["pollen_discount"], 0.5)
            self.assertIs(biology["selfing_fallback"], False)
            upgrades = [
                row for row in (json.loads(line) for line in (run / "events.jsonl").read_text().splitlines())
                if row.get("event") == "code_upgrade"
            ]
            self.assertEqual(len(upgrades), 1)
            self.assertEqual(upgrades[0]["from_version"], "evopoker-v8-legacy")
            self.assertIn("ecology.baseline_zoo", upgrades[0]["config_defaults_applied"])
            self.assertIn("biology.pollen_discount", upgrades[0]["config_defaults_applied"])

    def test_duplicate_fossil_gate_has_consistent_default_and_custom_fallback(self):
        default_config = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        self.assertEqual(_duplicate_fossil_min_hands(default_config), 450)
        self.assertEqual(_duplicate_fossil_min_hands({"fossil_min_hands": 600, "ecology": {}}), 300)
        self.assertEqual(
            _duplicate_fossil_min_hands({
                "fossil_min_hands": 900,
                "ecology": {"duplicate_hand_fraction": 0.4},
            }),
            360,
        )

    def test_partial_provenance_is_padded_before_appending_new_season_metadata(self):
        aligned = _align_ranking_provenance(
            [{"generation": 9, "hands": 30, "code_version": "v8"}], [10, 30],
        )
        self.assertEqual([item["hands"] for item in aligned], [10, 30])
        self.assertIsNone(aligned[0]["generation"])
        self.assertFalse(aligned[0]["provenance_recovered"])
        self.assertEqual(aligned[1]["generation"], 9)

    def test_partial_provenance_is_padded_before_appending_new_season_metadata(self):
        aligned = _align_ranking_provenance(
            [{"generation": 9, "hands": 30, "code_version": "v8"}], [10, 30],
        )
        self.assertEqual([item["hands"] for item in aligned], [10, 30])
        self.assertIsNone(aligned[0]["generation"])
        self.assertFalse(aligned[0]["provenance_recovered"])
        self.assertEqual(aligned[1]["generation"], 9)

    def test_provenance_backfill_aligns_partial_history_and_resolves_version_by_season(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            individual = Individual("provenance-bot", random_genome(random.Random(708), 0))
            individual.duplicate_score_history = [1.0, 2.0]
            individual.duplicate_panel_score_history = [11.0, 12.0]
            individual.duplicate_hands_history = [100, 200]
            individual.duplicate_noise_history = [5.0, 5.0]
            individual.duplicate_ranking_history = [{
                "generation": 20, "hands": 200, "panel_id": "panel-20",
                "code_version": "v8", "policy_code_version": "policy-v8",
            }]
            individual.within_deme_energy_history = [1.0, 2.0]
            individual.within_deme_hands_history = [50, 60]
            individual.within_deme_ranking_history = [{"generation": 20, "hands": 60}]
            metrics_rows = [
                {
                    "generation": generation,
                    "training_panel_id": f"panel-{generation}",
                    "policy_code_version": f"policy-{generation}",
                    "energy_accounting": {"duplicate_panel": {"hands_by_individual": {individual.id: hands}}},
                }
                for generation, hands in ((10, 100), (20, 200))
            ]
            (directory / "metrics.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in metrics_rows), encoding="utf-8",
            )
            upgrade_rows = [
                {"event": "code_upgrade", "generation": 10, "from_version": "v6", "to_version": "v7"},
                {"event": "code_upgrade", "generation": 20, "from_version": "v7", "to_version": "v8"},
            ]
            (directory / "events.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in upgrade_rows), encoding="utf-8",
            )
            checkpoint = {
                "population": [[individual]], "output_offsets": {
                    "metrics.jsonl": (directory / "metrics.jsonl").stat().st_size,
                    "events.jsonl": (directory / "events.jsonl").stat().st_size,
                },
            }

            _backfill_score_history_provenance(checkpoint, directory)

        self.assertEqual(
            [(row["generation"], row["code_version"]) for row in individual.duplicate_ranking_history],
            [(10, "v7"), (20, "v8")],
        )
        self.assertEqual(
            [row["hands"] for row in individual.within_deme_ranking_history], [50, 60],
        )
        self.assertFalse(individual.within_deme_ranking_history[0]["provenance_recovered"])
        self.assertEqual(individual.within_deme_ranking_history[1]["generation"], 20)

    def test_ambiguous_legacy_hgt_clears_score_history_before_fossil_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            individual = Individual("hgt-recipient", random_genome(random.Random(709), 0))
            individual.energy_history = [1.0]
            individual.hands_history = [600]
            individual.within_deme_energy_history = [1.0]
            individual.within_deme_hands_history = [300]
            individual.duplicate_score_history = [10.0]
            individual.duplicate_panel_score_history = [10.0]
            individual.duplicate_hands_history = [300]
            individual.duplicate_noise_history = [5.0]
            hgt = {
                "generation": 5, "event": "horizontal_gene_transfer",
                "parameters": {"recipient": individual.id},
            }
            (directory / "events.jsonl").write_text(json.dumps(hgt) + "\n", encoding="utf-8")
            checkpoint = {
                "population": [[individual]], "output_offsets": {
                    "events.jsonl": (directory / "events.jsonl").stat().st_size,
                },
            }

            _backfill_score_history_provenance(checkpoint, directory)

        self.assertEqual(individual.energy_history, [])
        self.assertEqual(individual.hands_history, [])
        self.assertEqual(individual.duplicate_score_history, [])
        self.assertEqual(individual.duplicate_hands_history, [])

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
            config["ecology"].update({
                "selection_enabled": True, "duplicate_hand_fraction": 0.5,
                "selection_scale_bb_per_100": 10.0,
                "fitness_transform_scale_bb_per_100": 50.0,
                "selection_strength": 0.23, "selection_prior_variance": 1234.0,
                "selection_noise_sd_per_200_hands": 42.0,
                "duplicate_selection_prior_variance": 678.0,
                "duplicate_selection_noise_fallback_sd_per_200_hands": 31.0,
                "duplicate_noise_floor_sd_per_200_hands": 9.0,
                "duplicate_panel_fossil_min_hands": 1,
            })
            run = evolve(config, root / "run", workers=1, play_table=fake_play_table)
            resume_run(run, generations=2, workers=1, play_table=fake_play_table)
            fossils = [json.loads(line) for line in (run / "fossils.jsonl").read_text(encoding="utf-8").splitlines()]
            metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]

            self.assertTrue(fossils)
            self.assertTrue(all(record["run_seed"] == config["seed"] for record in fossils))
            self.assertTrue(all(record["run_id"] == metadata["run_id"] for record in fossils))
            self.assertEqual(metadata["effective_fitness_settings"]["fitness_transform_scale_bb_per_100"], 50.0)
            self.assertEqual(metadata["effective_fitness_settings"]["selection_strength"], 0.23)
            self.assertEqual(metadata["effective_fitness_settings"]["selection_noise_sd_per_200_hands"], 42.0)
            self.assertEqual(metadata["effective_fitness_settings"]["duplicate_selection_noise_fallback_sd_per_200_hands"], 31.0)
            self.assertEqual(metadata["effective_fitness_settings"]["duplicate_noise_floor_sd_per_200_hands"], 9.0)
            self.assertEqual(metadata["config"]["ecology"]["selection_scale_bb_per_100"], 10.0)
            self.assertTrue(metadata["policy_code_version"])
            self.assertTrue(all(record["effective_fitness_settings"]["fitness_transform_scale_bb_per_100"] == 50.0 for record in fossils))
            self.assertTrue(all(record["effective_fitness_settings"]["selection_strength"] == 0.23 for record in fossils))
            self.assertTrue(all(isinstance(record["training_panel_id"], str) for record in fossils))
            self.assertTrue(all(record["effective_fitness_settings"]["fitness_transform_scale_bb_per_100"] == 50.0 for record in metrics))
            self.assertTrue(all(record["effective_fitness_settings"]["selection_noise_sd_per_200_hands"] == 42.0 for record in metrics))
            self.assertTrue(all(isinstance(record["training_panel_id"], str) for record in metrics))
            self.assertTrue(all(record["policy_code_version"] for record in metrics))

    def test_format_two_checkpoint_without_run_id_repairs_before_truncating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            self.assertEqual(checkpoint["version"], 2)
            checkpoint.pop("run_id")
            checkpoint["code_version"] = "evopoker-paired-kinship-v3-callfloor"
            checkpoint.pop("duplicate_fitness_model_version", None)
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
            (run / "run.json").write_text(json.dumps({"seed": 1882, "damaged": True}), encoding="utf-8")
            (run / "metrics.jsonl").write_text("uncommitted output\n", encoding="utf-8")

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with checkpoint_path.open("rb") as stream:
                repaired = pickle.load(stream)
            metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(repaired["run_id"])
            self.assertEqual(repaired["run_id"], metadata["run_id"])
            self.assertEqual((run / "metrics.jsonl").read_text(encoding="utf-8"), "")
            self.assertTrue(any(event.get("event") == "code_upgrade" for event in events))

    def test_missing_run_id_is_recovered_from_committed_fossils(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            checkpoint.pop("run_id")
            (run / "fossils.jsonl").write_text(
                json.dumps({"id": "legacy-fossil", "generation": 0, "run_id": "fossil-run-id"}) + "\n",
                encoding="utf-8",
            )
            checkpoint["output_offsets"]["fossils.jsonl"] = (run / "fossils.jsonl").stat().st_size
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
            (run / "run.json").write_text(json.dumps({"seed": 1882, "damaged": True}), encoding="utf-8")

            resume_run(run, generations=0, workers=1, play_table=fake_play_table)

            with checkpoint_path.open("rb") as stream:
                repaired = pickle.load(stream)
            metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(repaired["run_id"], "fossil-run-id")
            self.assertEqual(metadata["run_id"], "fossil-run-id")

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
            (run / "metrics.jsonl").write_text("uncommitted sentinel\n", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "unsupported individual instance schema"):
                resume_run(run, generations=0, workers=1, play_table=fake_play_table)
            self.assertEqual((run / "metrics.jsonl").read_text(encoding="utf-8"), "uncommitted sentinel\n")

    def test_unknown_model_versions_are_rejected_before_output_truncation(self):
        for key, value, message in (
            ("kinship_model_version", 99, "kinship model version is unsupported"),
            ("duplicate_fitness_model_version", 2, "duplicate fitness model version is unsupported"),
        ):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = evolve(_config(root / "founders"), root / "run", play_table=fake_play_table)
                checkpoint_path = run / "checkpoint.pkl"
                with checkpoint_path.open("rb") as stream:
                    checkpoint = pickle.load(stream)
                checkpoint[key] = value
                with checkpoint_path.open("wb") as stream:
                    pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)
                (run / "metrics.jsonl").write_text("uncommitted sentinel\n", encoding="utf-8")

                with self.assertRaisesRegex(RuntimeError, message):
                    resume_run(run, generations=0, workers=1, play_table=fake_play_table)
                self.assertEqual((run / "metrics.jsonl").read_text(encoding="utf-8"), "uncommitted sentinel\n")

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
