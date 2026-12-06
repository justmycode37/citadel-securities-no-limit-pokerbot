from __future__ import annotations

import random
import unittest
from copy import deepcopy
import math

from evopoker.biology.genetics import Individual, random_genome
from evopoker.biology.speciation import detect_species
from evopoker.playground import _min_mating_success, _next_species_identifier


class SpeciationTests(unittest.TestCase):
    def test_legacy_isolation_threshold_converts_to_minimum_mating_success(self):
        self.assertAlmostEqual(_min_mating_success({"isolation_threshold": 0.72}), 0.28)
        self.assertAlmostEqual(_min_mating_success({"min_mating_success": 0.6}), 0.6)

    @staticmethod
    def _uniform_genome(value):
        genome = random_genome(random.Random(610), load_loci=0)
        for homologs in genome["chromosomes"].values():
            for homolog in homologs:
                for allele in homolog["alleles"]:
                    allele["value"] = value
        return genome

    def test_mating_success_uses_configured_attempts_and_selection_mode(self):
        distance = math.sqrt(-math.log(0.60) / 10.0)
        left = Individual("left", self._uniform_genome(0.0), age=1)
        right = Individual("right", self._uniform_genome(distance), age=1)
        species_counter = [0]
        def new_label():
            species_counter[0] += 1
            return f"sp-test-{species_counter[0]}"
        one_attempt = detect_species(
            [left, right], hybrid_strength=10.0, min_mating_success=0.90,
            mating_attempts=1, label_factory=new_label,
        )
        self.assertEqual(len(one_attempt), 2)
        three_attempts = detect_species(
            [left, right], hybrid_strength=10.0, min_mating_success=0.90,
            mating_attempts=3, label_factory=new_label,
        )
        self.assertEqual(len(three_attempts), 1)
        ignored_incompatibility = detect_species(
            [Individual("far-a", self._uniform_genome(0.0)), Individual("far-b", self._uniform_genome(1.0))],
            hybrid_strength=100.0, min_mating_success=0.99, selection_enabled=False,
        )
        self.assertEqual(len(ignored_incompatibility), 1)

    def test_species_labels_are_monotonic_and_never_reused_after_extinction(self):
        zero, one, middle = (self._uniform_genome(value) for value in (0.0, 1.0, 0.5))
        population = [
            Individual("a1", deepcopy(zero), age=1), Individual("a2", deepcopy(zero), age=1),
            Individual("b1", deepcopy(one), age=1), Individual("b2", deepcopy(one), age=1),
        ]
        checkpoint = {"next_species_label": 0}
        allocate = lambda: _next_species_identifier(checkpoint)
        first = detect_species(
            population, hybrid_strength=10.0, min_mating_success=0.28,
            label_factory=allocate,
        )
        self.assertEqual(len(first), 2)
        historic_labels = {individual.species for individual in population}
        self.assertEqual(len(historic_labels), 2)
        population = [item for item in population if item.id.startswith("a")]
        population.append(Individual("c", middle, age=1))
        second = detect_species(
            population, hybrid_strength=10.0, min_mating_success=0.28,
            label_factory=allocate,
        )
        current_labels = {individual.species for individual in population}
        self.assertEqual(len(second), 2)
        self.assertEqual(len(current_labels), 2)
        self.assertTrue(current_labels - historic_labels)
        self.assertEqual(len(current_labels & historic_labels), 1)
        self.assertEqual(checkpoint["next_species_label"], 3)


if __name__ == "__main__":
    unittest.main()
