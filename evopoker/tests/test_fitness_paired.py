from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from evopoker.biology.genetics import Individual, random_genome
from evopoker.biology.population import shrunk_bb_per_100, shrunk_paired_bb_per_100
from evopoker.playground import _refresh_training_panel, play_season


class _Result:
    def __init__(self, net_bb, hands):
        self.net_bb = net_bb
        self.hands = hands


class PairedFitnessTests(unittest.TestCase):
    def test_duplicate_component_uses_its_empirical_noise(self):
        paired = shrunk_paired_bb_per_100([100.0], [200], [10.0], prior_variance=1000.0)
        old_noise = shrunk_bb_per_100([200.0], [200], prior_variance=1000.0, noise_sd_per_200_hands=65.0)
        self.assertGreater(paired, old_noise)
        self.assertAlmostEqual(paired, 100.0 * 1000.0 / 1100.0)

    def test_duplicate_deals_are_shared_and_candidate_rotates_through_every_seat(self):
        rng = random.Random(18)
        adults = [
            Individual(f"adult-{index}", random_genome(rng, load_loci=0), age=2, deme=0)
            for index in range(6)
        ]
        paired_deals: dict[str, dict[int, tuple[int, int]]] = {adult.id: {} for adult in adults}
        candidate_stream_ids: dict[str, dict[int, str]] = {adult.id: {} for adult in adults}

        def recording_table(seats, hands, climate, seed):
            genomes = [index for index, seat in enumerate(seats) if seat["kind"] == "genome"]
            if len(genomes) == 1:
                candidate_index = genomes[0]
                candidate_id = seats[candidate_index]["paired_source_id"]
                candidate_stream_ids[candidate_id][candidate_index] = seats[candidate_index]["id"]
                paired_deals[candidate_id][candidate_index] = (seed, hands)
                value = ((seed % 19) - 9) * hands / 100.0
                net = [0.0] * len(seats)
                net[candidate_index] = value
                return _Result(net, hands)
            return _Result([0.0] * len(seats), hands)

        checkpoint = {}
        accounting = play_season(
            [adults], {"stack_bb": 100.0, "ante_bb": 0.0, "table_size": 6},
            {
                "hands_per_table": 24,
                "tables_per_individual_per_season": 1,
                "duplicate_hand_fraction": 0.5,
                "selection_enabled": True,
                "cross_deme_visitor_rate": 0.0,
            },
            random.Random(99), recording_table, workers=1,
            generation=4, run_seed=123, checkpoint_state=checkpoint,
        )

        for adult in adults:
            self.assertEqual(set(paired_deals[adult.id]), set(range(6)))
            self.assertEqual(set(paired_deals[adult.id].values()), {
                (paired_deals[adults[0].id][seat][0], 2) for seat in range(6)
            })
            self.assertEqual(set(candidate_stream_ids[adult.id].values()), {
                f"training-candidate-d0-r{seat}" for seat in range(6)
            })
            self.assertEqual(adult.hands_history, [24])
            self.assertEqual(adult.within_deme_hands_history, [12])
            self.assertEqual(adult.duplicate_hands_history, [12])
        self.assertEqual(len(checkpoint["training_panel"]["seats"]), 7)
        self.assertEqual(accounting["fitness_configuration"]["duplicate_hand_fraction"], 0.5)
        self.assertEqual(len(accounting["fitness_components"]), 1)
        self.assertIn("duplicate_score_sd_bb_per_100", accounting)

    def test_panel_refresh_includes_only_old_fossils_and_is_frozen_between_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            fossils_path = Path(tmp) / "fossils.jsonl"
            records = [
                {"generation": 10, "id": "old", "phenotype": {"pf_open_early": 0.2}},
                {"generation": 20, "id": "young", "phenotype": {"pf_open_early": 0.8}},
            ]
            fossils_path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            state = {}
            ecology = {
                "baseline_zoo": [],
                "duplicate_panel_refresh_generations": 25,
                "duplicate_panel_fossil_min_age": 25,
                "duplicate_panel_fossil_count": 12,
            }

            first = _refresh_training_panel(state, ecology, 35, [], fossils_path, 9)
            fossil_ids = {seat["id"] for seat in first["seats"] if seat["id"].startswith("training-fossil-")}
            self.assertEqual(fossil_ids, {"training-fossil-old-g10"})
            self.assertIs(_refresh_training_panel(state, ecology, 40, [], fossils_path, 9), first)
            refreshed = _refresh_training_panel(state, ecology, 60, [], fossils_path, 9)
            fossil_ids = {seat["id"] for seat in refreshed["seats"] if seat["id"].startswith("training-fossil-")}
            self.assertEqual(fossil_ids, {"training-fossil-old-g10", "training-fossil-young-g20"})
            self.assertEqual(refreshed["last_refresh_generation"], 60)


if __name__ == "__main__":
    unittest.main()
