from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from evopoker.biology.genetics import Individual, random_genome
from evopoker.biology.population import shrunk_bb_per_100, shrunk_paired_bb_per_100
from evopoker.playground import (
    _fossil_score, _panel_lineups, _read_training_fossils, _refresh_training_panel,
    _training_panel_rotation_orders, _upgrade_duplicate_fitness_history,
    play_season,
)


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

    def test_balanced_rotations_cover_all_91_panel_entries_over_ten_generations(self):
        seats = (
            [{"kind": "baseline", "id": f"training-baseline-b{index}"} for index in range(7)]
            + [{"kind": "genome", "id": f"training-founder-f{index}"} for index in range(72)]
            + [{"kind": "genome", "id": f"training-fossil-x{index}"} for index in range(12)]
        )
        panel = {
            "seats": seats,
            "last_refresh_generation": 0,
            "rotation_orders": _training_panel_rotation_orders(seats, 123, 0),
        }
        played = set()
        for generation in range(10):
            lineups = _panel_lineups(panel, 6, generation, 0)
            self.assertEqual(len(lineups), 6)
            for lineup in lineups:
                self.assertEqual(len(lineup), 5)
                counts = {
                    "baseline": sum(seat["id"].startswith("training-baseline-") for seat in lineup),
                    "founder": sum(seat["id"].startswith("training-founder-") for seat in lineup),
                    "fossil": sum(seat["id"].startswith("training-fossil-") for seat in lineup),
                }
                self.assertEqual(counts, {"baseline": 1, "founder": 3, "fossil": 1})
                played.update(seat["id"] for seat in lineup)
        self.assertEqual(len(played), 91)

    def test_small_tables_rotate_categories_and_small_rosters_do_not_repeat_seats(self):
        seats = (
            [{"kind": "baseline", "id": f"training-baseline-b{index}"} for index in range(7)]
            + [{"kind": "genome", "id": f"training-founder-f{index}"} for index in range(72)]
            + [{"kind": "genome", "id": f"training-fossil-x{index}"} for index in range(12)]
        )
        panel = {
            "seats": seats,
            "last_refresh_generation": 0,
            "rotation_orders": _training_panel_rotation_orders(seats, 123, 0),
        }
        for table_size in (2, 3):
            categories = set()
            for generation in range(10):
                for lineup in _panel_lineups(panel, table_size, generation, 0):
                    self.assertEqual(len(lineup), table_size - 1)
                    identifiers = [seat["id"] for seat in lineup]
                    self.assertEqual(len(identifiers), len(set(identifiers)))
                    categories.update(
                        "baseline" if identifier.startswith("training-baseline-") else
                        "founder" if identifier.startswith("training-founder-") else "fossil"
                        for identifier in identifiers
                    )
            self.assertEqual(categories, {"baseline", "founder", "fossil"})

        small_seats = (
            [{"kind": "baseline", "id": f"training-baseline-b{index}"} for index in range(7)]
            + [{"kind": "genome", "id": f"training-founder-f{index}"} for index in range(3)]
        )
        small_panel = {
            "seats": small_seats,
            "rotation_orders": _training_panel_rotation_orders(small_seats, 123, 0),
        }
        for lineup in _panel_lineups(small_panel, 6, 0, 0):
            identifiers = [seat["id"] for seat in lineup]
            self.assertEqual(len(lineup), 5)
            self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_fossil_panel_deduplicates_identical_genomes_and_keeps_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            fossils_path = Path(tmp) / "fossils.jsonl"
            phenotype = {"pf_open_early": 0.5}
            rows = [
                {"generation": 1, "id": "old", "phenotype": phenotype, "genome": {"g": 1}},
                {"generation": 2, "id": "new", "phenotype": phenotype, "genome": {"g": 1}},
            ]
            fossils_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            fossils = _read_training_fossils(fossils_path, generation=5, min_age=0)

            self.assertEqual(len(fossils), 1)
            self.assertEqual(fossils[0]["source_id"], "new")

    def test_old_panel_cache_is_rebuilt_and_duplicate_fossils_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            fossils_path = Path(tmp) / "fossils.jsonl"
            genome = {"same": "genome"}
            phenotype = {"pf_open_early": 0.5}
            fossils_path.write_text("".join(json.dumps(row) + "\n" for row in (
                {"generation": 2, "id": "old", "phenotype": phenotype, "genome": genome},
                {"generation": 3, "id": "new", "phenotype": phenotype, "genome": genome},
            )), encoding="utf-8")
            state = {"training_panel": {
                "last_refresh_generation": 0,
                "seats": [
                    {"kind": "genome", "id": "training-fossil-old-g2"},
                    {"kind": "genome", "id": "training-fossil-new-g3"},
                ],
            }}

            panel = _refresh_training_panel(
                state, {"duplicate_panel_fossil_count": 12, "duplicate_panel_fossil_min_age": 0},
                4, [], fossils_path, 7,
            )

            fossil_seats = [seat for seat in panel["seats"] if seat["id"].startswith("training-fossil-")]
            self.assertEqual(panel["format_version"], 2)
            self.assertEqual([seat["id"] for seat in fossil_seats], ["training-fossil-new-g3"])

    def test_duplicate_fitness_centers_candidates_and_reports_absolute_panel_mean(self):
        rng = random.Random(19)
        adults = [
            Individual(f"centered-{index}", random_genome(rng, load_loci=0), age=2, deme=0)
            for index in range(6)
        ]

        def common_offset_table(seats, hands, climate, seed):
            candidate_index = next(
                index for index, seat in enumerate(seats)
                if seat.get("id", "").startswith("training-candidate-")
            )
            net = [0.0] * len(seats)
            net[candidate_index] = 3.5 * hands  # +350 bb/100 for every candidate
            return _Result(net, hands)

        accounting = play_season(
            [adults], {"stack_bb": 100.0, "ante_bb": 0.0, "table_size": 6},
            {
                "hands_per_table": 600, "tables_per_individual_per_season": 1,
                "duplicate_hand_fraction": 1.0, "within_deme_fitness_weight": 0.0,
                "duplicate_fitness_weight": 1.0, "selection_enabled": True,
                "duplicate_noise_floor_sd_per_200_hands": 5.0,
            },
            random.Random(20), common_offset_table, workers=1,
            generation=4, run_seed=124, checkpoint_state={},
        )

        self.assertTrue(all(item.duplicate_score_history == [0.0] for item in adults))
        self.assertTrue(all(abs(item.fitness - 1.0) < 1e-12 for item in adults))
        self.assertEqual(accounting["duplicate_panel_absolute_mean_bb_per_100_by_deme"], [350.0])
        self.assertAlmostEqual(
            accounting["fitness_components"][0]["duplicate"]["mean_shrunk_bb_per_100"], 0.0,
        )
        self.assertTrue(accounting["duplicate_panel"]["played_panel_ids"])

    def test_legacy_absolute_duplicate_scores_are_diagnostic_only_after_upgrade(self):
        individual = Individual("legacy", random_genome(random.Random(20), 0))
        individual.duplicate_score_history = [350.0]
        individual.duplicate_hands_history = [200]
        individual.duplicate_noise_history = [42.0]
        individual.duplicate_panel_score_history = []
        checkpoint = {"population": [[individual]]}

        _upgrade_duplicate_fitness_history(checkpoint)

        self.assertEqual(individual.duplicate_panel_score_history, [350.0])
        self.assertEqual(individual.duplicate_score_history, [])
        self.assertEqual(individual.duplicate_hands_history, [])
        self.assertEqual(individual.duplicate_noise_history, [])
        self.assertEqual(checkpoint["duplicate_fitness_model_version"], 1)

    def test_fossil_ranking_uses_centered_multiseason_duplicate_history(self):
        rng = random.Random(21)
        centered_winner = Individual("centered-winner", random_genome(rng, 0))
        raw_offset_winner = Individual("raw-offset-winner", random_genome(rng, 0))
        centered_winner.duplicate_score_history = [15.0, 15.0]
        centered_winner.duplicate_hands_history = [200, 200]
        centered_winner.duplicate_noise_history = [5.0, 5.0]
        centered_winner.duplicate_panel_score_history = [365.0, 365.0]
        raw_offset_winner.duplicate_score_history = [-5.0, -5.0]
        raw_offset_winner.duplicate_hands_history = [200, 200]
        raw_offset_winner.duplicate_noise_history = [5.0, 5.0]
        raw_offset_winner.duplicate_panel_score_history = [495.0, 495.0]

        self.assertGreater(
            sum(raw_offset_winner.duplicate_panel_score_history),
            sum(centered_winner.duplicate_panel_score_history),
        )
        self.assertGreater(
            _fossil_score(centered_winner, {}), _fossil_score(raw_offset_winner, {}),
        )


if __name__ == "__main__":
    unittest.main()
