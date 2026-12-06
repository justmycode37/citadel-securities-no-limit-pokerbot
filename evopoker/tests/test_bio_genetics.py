from __future__ import annotations

import random
import unittest
from unittest.mock import patch

from evopoker.biology.genetics import (
    GENES_BY_CHROMOSOME, STRATEGY_GENES, Individual, make_gamete, make_offspring, random_genome,
)
from evopoker.playground import _seat_spec


def set_homolog_values(genome, gene, values):
    for chrom, names in GENES_BY_CHROMOSOME.items():
        if gene in names:
            index = names.index(gene)
            for homolog, value in enumerate(values):
                genome["chromosomes"][chrom][homolog]["alleles"][index]["value"] = value
            return
    raise KeyError(gene)


def set_homozygous_gene(genome, gene, value):
    set_homolog_values(genome, gene, (value, value))


class GeneticsTests(unittest.TestCase):
    def test_recombination_diagnostics_count_a_real_switch_and_suppressed_crossover(self):
        from evopoker.biology.genetics import CHROMOSOMES

        genome = random_genome(random.Random(900), load_loci=0)
        for chromosome in CHROMOSOMES:
            first, second = genome["chromosomes"][chromosome]
            for allele in first["alleles"]:
                allele["value"] = 0.0
            for allele in second["alleles"]:
                allele["value"] = 1.0
        genome["chromosomes"]["preflop"][0]["inversions"] = [[3, 6]]
        set_homozygous_gene(genome, "lh_recombination", 1.0)
        set_homozygous_gene(genome, "lh_mutation_rate", 0.0)

        class ScriptedMeiosis:
            def __init__(self):
                self.start_draws = 0
                self.crossover_points = iter((2, 4))

            def randrange(self, start, stop=None):
                if stop is None:
                    self.start_draws += 1
                    return 0
                return next(self.crossover_points)

            @staticmethod
            def random():
                return 0.5

        poisson_counts = [0] * len(CHROMOSOMES)
        poisson_counts[CHROMOSOMES.index("preflop")] = 2
        diagnostics = {}
        with patch("evopoker.biology.genetics._poisson", side_effect=poisson_counts):
            gamete = make_gamete(genome, ScriptedMeiosis(), base_mutation_rate=0.0, diagnostics=diagnostics)

        switch_counts = diagnostics["realized_switch_counts_by_chromosome"]
        self.assertEqual(diagnostics["gamete_count"], 1)
        self.assertEqual(switch_counts["preflop"], 1)
        self.assertTrue(all(
            switch_counts[chromosome] == 0 for chromosome in CHROMOSOMES if chromosome != "preflop"
        ))
        values = [allele["value"] for allele in gamete["chromosomes"]["preflop"]["alleles"]]
        self.assertEqual(values[:2], [0.0, 0.0])
        self.assertEqual(values[2:], [1.0] * (len(values) - 2))

    def test_mendelian_segregation_is_one_to_one(self):
        rng = random.Random(901)
        genome = random_genome(rng, load_loci=0)
        set_homolog_values(genome, "pf_open_early", (0.0, 1.0))
        set_homozygous_gene(genome, "lh_recombination", 0.0)
        set_homozygous_gene(genome, "lh_mutation_rate", 0.0)
        observed = [make_gamete(genome, rng, base_mutation_rate=0.0)["chromosomes"]["preflop"]["alleles"][0]["value"] for _ in range(3000)]
        fraction_one = sum(value > 0.5 for value in observed) / len(observed)
        self.assertAlmostEqual(fraction_one, 0.5, delta=0.035)

    def test_recombination_frequency_increases_with_gene_distance(self):
        rng = random.Random(221)
        genome = random_genome(rng, load_loci=0)
        for chrom, names in GENES_BY_CHROMOSOME.items():
            for index in range(len(names)):
                set_homolog_values(genome, names[index], (0.0, 1.0))
        set_homozygous_gene(genome, "lh_recombination", 0.75)
        set_homozygous_gene(genome, "lh_mutation_rate", 0.0)
        near_recombinants = 0
        far_recombinants = 0
        samples = 5000
        for _ in range(samples):
            haplotype = make_gamete(genome, rng, base_mutation_rate=0.0)["chromosomes"]["preflop"]["alleles"]
            first = haplotype[0]["value"] > 0.5
            near = haplotype[1]["value"] > 0.5
            far = haplotype[11]["value"] > 0.5
            near_recombinants += first != near
            far_recombinants += first != far
        self.assertGreater(far_recombinants / samples, near_recombinants / samples + 0.18)

    def test_dominant_allele_masks_recessive_allele(self):
        genome = random_genome(random.Random(5), load_loci=0)
        set_homolog_values(genome, "pf_open_early", (1.0, 0.0))
        chrom = "preflop"
        index = GENES_BY_CHROMOSOME[chrom].index("pf_open_early")
        genome["chromosomes"][chrom][0]["alleles"][index]["dominance"] = 1.0
        genome["chromosomes"][chrom][1]["alleles"][index]["dominance"] = 0.0
        self.assertEqual(Individual("x", genome).phenotype()["pf_open_early"], 1.0)

    def test_arena_seat_exposes_strategy_phenotype_only(self):
        individual = Individual("x", random_genome(random.Random(7), load_loci=0))
        self.assertEqual(set(_seat_spec(individual)["phenotype"]), set(STRATEGY_GENES))

    def test_cross_ancestry_is_averaged_instead_of_labeled_only_mixed(self):
        rng = random.Random(8)
        first = Individual("neon", random_genome(rng, load_loci=0), founder="neon", ancestry={"neon": 1.0})
        second = Individual("sol", random_genome(rng, load_loci=0), founder="sol", ancestry={"sol": 1.0})
        child = make_offspring("child", first, second, rng, 1, 0, base_mutation_rate=0.0)
        self.assertEqual(child.founder, "mixed")
        self.assertAlmostEqual(child.ancestry["neon"], 0.5)
        self.assertAlmostEqual(child.ancestry["sol"], 0.5)
        self.assertAlmostEqual(sum(child.ancestry.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
