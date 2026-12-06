from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from evopoker.biology.genetics import Individual, random_genome
from evopoker.playground import _append_generation_outputs, _duplicate_fossil_min_hands


class FossilRankingProvenanceTests(unittest.TestCase):
    def test_default_gate_is_450_and_within_deme_fallback_records_its_source(self):
        default_config = json.loads(
            (Path(__file__).parents[1] / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        self.assertEqual(_duplicate_fossil_min_hands(default_config), 450)
        self.assertEqual(_duplicate_fossil_min_hands({"fossil_min_hands": 600, "ecology": {}}), 300)
        individual = Individual(
            "within-ranked", random_genome(random.Random(770), load_loci=0),
            energy_history=[0.0], hands_history=[900],
        )
        individual.within_deme_energy_history = [0.0]
        individual.within_deme_hands_history = [600]
        individual.within_deme_ranking_history = [{
            "generation": 7, "hands": 600, "panel_id": None,
            "code_version": "sim-v8", "policy_code_version": "policy-v8",
        }]

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _append_generation_outputs(
                directory, 8, [[individual]], {}, [], [],
                {"fossil_count": 1, "fossil_min_hands": 600, "ecology": {}},
            )
            fossils = [
                json.loads(line)
                for line in (directory / "fossils.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(fossils), 1)
        self.assertEqual(fossils[0]["ranking_hands"], 600)
        self.assertEqual(fossils[0]["ranking_provenance"]["source"], "within_deme")
        self.assertEqual(fossils[0]["ranking_panel_ids"], [])

    def test_gate_uses_centered_ranking_hands_and_persists_their_provenance(self):
        genome = random_genome(random.Random(771), load_loci=0)
        ranked = Individual(
            "ranked", genome,
            energy_history=[0.0], hands_history=[300],
            founder="neon", ancestry={"neon": 1.0},
        )
        ranked.duplicate_score_history = [10.0, 11.0, 12.0]
        ranked.duplicate_hands_history = [150, 150, 150]
        ranked.duplicate_noise_history = [4.0, 4.0, 4.0]
        ranked.duplicate_ranking_history = [
            {
                "generation": generation,
                "hands": 150,
                "panel_id": f"panel-{generation}",
                "code_version": "sim-v8",
                "policy_code_version": f"policy-{generation}",
            }
            for generation in (10, 11, 12)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _append_generation_outputs(
                directory, 13, [[ranked]],
                {
                    "effective_fitness_settings": {"duplicate_fitness_weight": 0.85},
                    "policy_code_version": "policy-12",
                    "training_panel_id": "panel-current",
                },
                [], [],
                {
                    "fossil_count": 1,
                    "fossil_min_hands": 600,
                    "ecology": {
                        "duplicate_panel_fossil_min_hands": 450,
                        "duplicate_selection_prior_variance": 1000.0,
                        "duplicate_selection_noise_fallback_sd_per_200_hands": 5.0,
                    },
                },
                run_seed=99,
                run_id="run-provenance",
            )
            fossils = [
                json.loads(line)
                for line in (directory / "fossils.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(len(fossils), 1)
        fossil = fossils[0]
        self.assertEqual(fossil["hands"], 300)
        self.assertEqual(fossil["ranking_hands"], 450)
        self.assertEqual(fossil["ranking_seasons"], 3)
        self.assertEqual(fossil["ranking_panel_ids"], ["panel-10", "panel-11", "panel-12"])
        self.assertEqual(fossil["ranking_code_versions"], ["sim-v8"])
        self.assertEqual(fossil["ranking_policy_code_versions"], ["policy-10", "policy-11", "policy-12"])
        self.assertEqual(
            [item["hands"] for item in fossil["ranking_provenance"]["observations"]],
            [150, 150, 150],
        )

    def test_combined_hands_do_not_pass_a_short_duplicate_ranking_history(self):
        individual = Individual(
            "too-few-ranked-hands", random_genome(random.Random(772), load_loci=0),
            energy_history=[0.0], hands_history=[600],
        )
        individual.duplicate_score_history = [1.0]
        individual.duplicate_hands_history = [150]
        individual.duplicate_noise_history = [5.0]
        individual.duplicate_ranking_history = [{
            "generation": 9, "hands": 150, "panel_id": "panel-9",
            "code_version": "sim-v8", "policy_code_version": "policy-9",
        }]

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            _append_generation_outputs(
                directory, 10, [[individual]], {}, [], [],
                {
                    "fossil_count": 1, "fossil_min_hands": 600,
                    "ecology": {"duplicate_panel_fossil_min_hands": 450},
                },
            )
            fossil_path = directory / "fossils.jsonl"
            fossil_rows = fossil_path.read_text(encoding="utf-8").splitlines() if fossil_path.exists() else []

        self.assertEqual(fossil_rows, [])


if __name__ == "__main__":
    unittest.main()
