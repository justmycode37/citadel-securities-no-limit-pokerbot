from __future__ import annotations

import random
import unittest
from unittest.mock import patch

from evopoker.biology.events import apply_events
from evopoker.biology.genetics import GENE_LOCATIONS, Individual, random_genome


class _FirstChoiceRandom(random.Random):
    def choice(self, sequence):
        return sequence[0]


def _scored_individual(identifier: str) -> Individual:
    genome = random_genome(random.Random(811), load_loci=0)
    chromosome, index = GENE_LOCATIONS["pf_open_early"]
    for homolog in genome["chromosomes"][chromosome]:
        homolog["alleles"][index]["value"] = 0.5
    individual = Individual(identifier, genome, age=2, deme=0)
    individual.energy_history = [1.0]
    individual.hands_history = [100]
    individual.within_deme_energy_history = [1.0]
    individual.within_deme_hands_history = [50]
    individual.within_deme_ranking_history = [{"generation": 1}]
    individual.duplicate_score_history = [3.0]
    individual.duplicate_panel_score_history = [13.0]
    individual.duplicate_hands_history = [50]
    individual.duplicate_noise_history = [5.0]
    individual.duplicate_ranking_history = [{"generation": 1}]
    individual.fitness = 1.5
    return individual


class HGTScoreResetTests(unittest.TestCase):
    def test_hgt_resets_score_histories_when_strategy_phenotype_changes(self):
        recipient = _scored_individual("recipient")
        donor = _scored_individual("donor")

        def transfer_strategy(recipient, donor, rng):
            chromosome, index = GENE_LOCATIONS["pf_open_early"]
            for homolog in recipient.genome["chromosomes"][chromosome]:
                homolog["alleles"][index]["value"] = 0.9
            return {"transferred_chromosome": chromosome}

        with patch("evopoker.biology.events.transfer_segment", side_effect=transfer_strategy):
            _, _, _, _, _, events = apply_events(
                [[recipient, donor]], 2,
                {"horizontal_gene_transfer": {"probability": 1.0, "parameters": {}}},
                {}, _FirstChoiceRandom(9), lambda: "new-id", base_capacities=[2],
            )

        event = next(row for row in events if row["event"] == "horizontal_gene_transfer")
        self.assertTrue(event["parameters"]["strategy_phenotype_changed"])
        self.assertTrue(event["parameters"]["score_history_reset"])
        self.assertEqual(recipient.energy_history, [])
        self.assertEqual(recipient.hands_history, [])
        self.assertEqual(recipient.within_deme_energy_history, [])
        self.assertEqual(recipient.within_deme_hands_history, [])
        self.assertEqual(recipient.within_deme_ranking_history, [])
        self.assertEqual(recipient.duplicate_score_history, [])
        self.assertEqual(recipient.duplicate_panel_score_history, [])
        self.assertEqual(recipient.duplicate_hands_history, [])
        self.assertEqual(recipient.duplicate_noise_history, [])
        self.assertEqual(recipient.duplicate_ranking_history, [])
        self.assertEqual(recipient.fitness, 1.0)

    def test_hgt_that_preserves_strategy_phenotype_keeps_score_history(self):
        recipient = _scored_individual("recipient")
        donor = _scored_individual("donor")

        def transfer_neutral(recipient, donor, rng):
            chromosome, index = GENE_LOCATIONS["neutral_a"]
            for homolog in recipient.genome["chromosomes"][chromosome]:
                homolog["alleles"][index]["value"] = 0.9
            return {"transferred_chromosome": chromosome}

        with patch("evopoker.biology.events.transfer_segment", side_effect=transfer_neutral):
            _, _, _, _, _, events = apply_events(
                [[recipient, donor]], 2,
                {"horizontal_gene_transfer": {"probability": 1.0, "parameters": {}}},
                {}, _FirstChoiceRandom(10), lambda: "new-id", base_capacities=[2],
            )

        event = next(row for row in events if row["event"] == "horizontal_gene_transfer")
        self.assertFalse(event["parameters"]["strategy_phenotype_changed"])
        self.assertEqual(recipient.duplicate_score_history, [3.0])
        self.assertEqual(recipient.energy_history, [1.0])


if __name__ == "__main__":
    unittest.main()
