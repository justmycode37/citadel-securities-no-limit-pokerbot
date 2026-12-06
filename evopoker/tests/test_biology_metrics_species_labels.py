from __future__ import annotations

import random
import unittest

from evopoker.biology.genetics import Individual, random_genome
from evopoker.biology.speciation import detect_species, is_allocated_species_id


class SpeciesLabelAllocationTests(unittest.TestCase):
    def test_standalone_generation_fallback_does_not_reuse_extinct_label(self):
        individual = Individual("one", random_genome(random.Random(990), load_loci=0))
        detect_species([individual], generation=0)
        first_label = individual.species

        individual.species = "founder"
        detect_species([individual], generation=1)

        self.assertTrue(is_allocated_species_id(first_label))
        self.assertTrue(is_allocated_species_id(individual.species))
        self.assertNotEqual(individual.species, first_label)


if __name__ == "__main__":
    unittest.main()
