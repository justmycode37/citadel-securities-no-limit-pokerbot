from __future__ import annotations

import math
import random
import unittest
from copy import deepcopy
from dataclasses import dataclass

from evopoker.biology.genetics import Individual, random_genome
from evopoker.playground import play_season


@dataclass
class FakeTableResult:
    net_bb: list[float]
    hands: int
    stats: list[dict]


class ArenaBiologyTests(unittest.TestCase):
    def test_default_season_seats_each_adult_at_three_random_tables(self):
        rng = random.Random(554)
        individuals = [Individual(f"adult-{i}", random_genome(rng, load_loci=0), age=2) for i in range(12)]
        seat_counts = {individual.id: 0 for individual in individuals}

        def recording_table(seats, n_hands, climate, seed):
            self.assertEqual(n_hands, 100)
            for seat in seats:
                if seat["kind"] == "genome":
                    seat_counts[seat["id"]] += 1
            return fake_play_table(seats, n_hands, climate, seed)

        play_season(
            [individuals], {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 6},
            {"baseline_zoo": [], "selection_enabled": True},
            random.Random(555), recording_table, workers=1,
        )
        self.assertEqual(set(seat_counts.values()), {3})
        self.assertTrue(all(ind.hands_history == [300] for ind in individuals))

    def test_identical_genomes_get_equal_shrunk_fitness_without_deme_z_scoring(self):
        rng = random.Random(556)
        genome = random_genome(rng, load_loci=0)
        individuals = [Individual(f"clone-{i}", deepcopy(genome), age=2) for i in range(12)]

        def same_return_table(seats, n_hands, climate, seed):
            return FakeTableResult([0.0004] * len(seats), n_hands, [{} for _ in seats])

        play_season(
            [individuals], {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 6},
            {"hands_per_table": 200, "tables_per_individual_per_season": 3,
             "selection_enabled": True, "selection_strength": 0.7},
            random.Random(557), same_return_table, workers=1,
        )
        fitnesses = [individual.fitness for individual in individuals]
        self.assertEqual(len(set(fitnesses)), 1)
        self.assertGreater(fitnesses[0], 1.0)
        self.assertLess(fitnesses[0], 1.001)
        self.assertTrue(all(ind.hands_history == [600] for ind in individuals))


def fake_play_table(seats, n_hands, climate, seed):
    """Seeded cyclic interaction plus a small continuous trait advantage."""
    rng = random.Random(seed)
    values = []
    styles = []
    for seat in seats:
        p = seat.get("phenotype", {})
        values.append(float(p.get("pf_open_early", 0.5)))
        styles.append(min(2, int(float(p.get("agg_river_bluff", 0.5)) * 3)))
    matrix = ((0.0, -1.0, 1.0), (1.0, 0.0, -1.0), (-1.0, 1.0, 0.0))
    mean_value = sum(values) / max(1, len(values))
    raw = []
    for i, value in enumerate(values):
        cyclic = sum(matrix[styles[i]][styles[j]] for j in range(len(seats)) if j != i) / max(1, len(seats) - 1)
        raw.append((value - mean_value) + 0.2 * cyclic + rng.gauss(0.0, 0.025))
    mean_raw = sum(raw) / max(1, len(raw))
    net = [(value - mean_raw) * max(1.0, n_hands / 10) for value in raw]
    return FakeTableResult(net, n_hands, [{"vpip": 0.0, "pfr": 0.0} for _ in seats])
