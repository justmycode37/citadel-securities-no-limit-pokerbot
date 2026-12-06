from __future__ import annotations

import random
import unittest

from evopoker.biology.events import apply_events
from evopoker.biology.genetics import GENES_BY_CHROMOSOME, Individual, random_genome
from evopoker.biology.metrics import snapshot_metrics
from evopoker.biology.population import migrate, reproduce_generation
from evopoker.tests.test_bio_arena import fake_play_table
from evopoker.playground import evolve


def set_gene(genome, gene, value):
    for chrom, names in GENES_BY_CHROMOSOME.items():
        if gene in names:
            idx = names.index(gene)
            for homolog in genome["chromosomes"][chrom]:
                homolog["alleles"][idx]["value"] = value
            return


def neutral_heterozygosity(deme):
    chrom, idx = "neutral", GENES_BY_CHROMOSOME["neutral"].index("neutral_a")
    alleles = [item.genome["chromosomes"][chrom][h]["alleles"][idx]["value"] for item in deme for h in range(2)]
    ordered = sorted(alleles)
    n = len(ordered)
    return sum((2 * i - n + 1) * x for i, x in enumerate(ordered)) / (n * (n - 1) / 2)


class PopulationTests(unittest.TestCase):
    def test_neutral_heterozygosity_decays_under_finite_drift(self):
        rng = random.Random(340)
        base = random_genome(rng, load_loci=0)
        for gene in ("lh_mutation_rate", "lh_recombination", "lh_fecundity", "lh_choosiness", "lh_assortative", "lh_selfing"):
            set_gene(base, gene, 0.0 if gene != "lh_fecundity" else 0.5)
        deme = []
        for i in range(24):
            genome = __import__("copy").deepcopy(base)
            value = 0.0 if i < 12 else 1.0
            set_gene(genome, "neutral_a", value)
            deme.append(Individual(f"x{i}", genome, age=1, deme=0))
        initial = neutral_heterozygosity(deme)
        config = {
            "ecology": {"selection_enabled": False, "selection_strength": 0.0, "adult_survival": 0.78, "senescence": 0.0, "max_age": 100, "fecundity_strength": 0.0, "parent_selection_strength": 0.0},
            "biology": {"base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
        }
        pop = [deme]
        next_id = 24
        for generation in range(55):
            for item in pop[0]:
                item.fitness = 1.0
                item.energy_history.append(0.0)
                item.hands_history.append(100)
            pop, next_id, _ = reproduce_generation(pop, [24], generation, rng, config, next_id)
        observed = neutral_heterozygosity(pop[0])
        expected = initial * (1 - 1 / (2 * 24)) ** 55
        self.assertLess(observed, initial)
        self.assertAlmostEqual(observed, expected, delta=0.28)

    def test_bottleneck_logs_corrected_diversity(self):
        rng = random.Random(74)
        deme = [Individual(f"d{i}", random_genome(rng, load_loci=0), age=1, deme=0) for i in range(30)]
        before = snapshot_metrics([deme], 0, [30], {}, selection_enabled=False)["heterozygosity"]["overall"]
        counter = [100]
        event_cfg = {"bottleneck": {"enabled": True, "probability": 1.0, "parameters": {"survivors": 3}}}
        _, _, _, _, _, logs = apply_events([deme], 0, event_cfg, {}, rng, lambda: f"e{counter.__setitem__(0, counter[0] + 1) or counter[0]}", base_capacities=[30])
        after = snapshot_metrics([deme], 0, [30], {}, selection_enabled=False)["heterozygosity"]["overall"]
        self.assertEqual(len(deme), 3)
        self.assertAlmostEqual(logs[0]["effect"]["heterozygosity_before"], before)
        self.assertAlmostEqual(logs[0]["effect"]["heterozygosity_after"], after)

    def test_selection_favors_high_open_gene_with_frequency_dependence(self):
        config = {
            "seed": 822, "generations": 12,
            "population": {"demes": 1, "capacity": 24},
            "demes": [{"name": "select", "founder_authors": []}],
            "climate": {"stack_bb": 30.0, "ante_bb": 0.0, "table_size": 6},
            "biology": {"load_loci": 4, "base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
            "ecology": {"hands_per_table": 10, "selection_enabled": True, "selection_strength": 0.08, "parent_selection_strength": 1.4, "adult_survival": 0.9, "senescence": 0.0, "max_age": 40, "fecundity_strength": 0.0, "baseline_table_fraction": 0.0, "baseline_zoo": [], "cross_deme_visitor_rate": 0.0},
            "migration": {"rate": 0.0}, "runtime": {"workers": 1}, "fossil_count": 0, "events": {},
        }
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            # Random-genome founders: keep this test independent of the LLM founder files.
            empty = Path(tmp) / "no-founders"
            empty.mkdir()
            config["founders"] = {"directory": str(empty)}
            run = evolve(config, Path(tmp) / "select", play_table=fake_play_table)
            rows = [__import__("json").loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        start = rows[0]["allele_frequencies"]["pf_open_early"]
        end = rows[-1]["allele_frequencies"]["pf_open_early"]
        self.assertGreater(end, start + 0.04)

    def test_migration_uses_individual_bernoulli_trials(self):
        rng = random.Random(122)
        demes = [
            [Individual(f"d{deme}-{idx}", random_genome(rng, load_loci=0), age=1, deme=deme) for idx in range(48)]
            for deme in range(4)
        ]
        records = migrate(demes, 0.01, "island", random.Random(0), [48] * 4)
        self.assertGreater(len(records), 0)
        self.assertEqual([len(deme) for deme in demes], [48] * 4)

    def test_migration_resolves_full_deme_cycle_and_logs_only_unblocked_transfers(self):
        rng = random.Random(123)
        demes = [
            [Individual(f"resident-{index}", random_genome(rng, load_loci=0), age=1, deme=index)]
            for index in range(3)
        ]
        records = migrate(
            demes, 1.0, "island", random.Random(0), [1, 1, 1],
            blocked_edges={(0, 1), (1, 0), (0, 2), (2, 0)},
        )
        self.assertEqual({row["individual"] for row in records}, {"resident-1", "resident-2"})
        self.assertEqual(len(records), 2)
        self.assertTrue(all((row["from"], row["to"]) not in {(0, 1), (1, 0), (0, 2), (2, 0)} for row in records))
        self.assertEqual([len(deme) for deme in demes], [1, 1, 1])
        self.assertEqual({row["individual"] for row in records}, {deme[0].id for deme in demes[1:]})

    def test_continuous_allele_metrics_handle_monomorphism_and_isolation(self):
        rng = random.Random(89)
        mono = [Individual(f"m{i}", random_genome(rng, load_loci=0), age=1) for i in range(8)]
        for item in mono:
            for homologs in item.genome["chromosomes"].values():
                for homolog in homologs:
                    for allele in homolog["alleles"]:
                        allele["value"] = 0.5
        monomorphic = snapshot_metrics([mono], 0, [8], {})
        self.assertAlmostEqual(monomorphic["heterozygosity"]["overall"], 0.0)
        self.assertAlmostEqual(monomorphic["inbreeding_coefficient"], 0.0)
        self.assertAlmostEqual(monomorphic["fst"], 0.0)
        regression_individual = Individual("regression", random_genome(rng, load_loci=0), age=1)
        neutral_history = [(generation, 0.9 ** generation) for generation in range(14)]
        current_neutral = 0.9 ** 14
        for index in range(len(GENES_BY_CHROMOSOME["neutral"])):
            for homolog_index, value in enumerate((0.0, current_neutral)):
                regression_individual.genome["chromosomes"]["neutral"][homolog_index]["alleles"][index]["value"] = value
        regressed = snapshot_metrics(
            [[regression_individual]], 14, [1], {}, neutral_het_history=neutral_history,
            neutral_het_history_by_deme=[[]],
        )
        self.assertAlmostEqual(regressed["metapopulation_effective_population_size"], 5.0, delta=0.6)
        self.assertEqual(regressed["effective_population_size_by_deme"], [None])
        early = snapshot_metrics(
            [[regression_individual]], 3, [1], {}, neutral_het_history=[(0, 1.0), (1, 0.9), (2, 0.81)],
            neutral_het_history_by_deme=[[]],
        )
        self.assertIsNone(early["metapopulation_effective_population_size"])

        left = [Individual(f"l{i}", random_genome(rng, load_loci=0), age=1, deme=0) for i in range(6)]
        right = [Individual(f"r{i}", random_genome(rng, load_loci=0), age=1, deme=1) for i in range(6)]
        for group, value in ((left, 0.0), (right, 1.0)):
            for item in group:
                for homologs in item.genome["chromosomes"].values():
                    for homolog in homologs:
                        for allele in homolog["alleles"]:
                            allele["value"] = value
        separated = snapshot_metrics([left, right], 0, [6, 6], {})
        self.assertAlmostEqual(separated["fst"], 1.0)
        self.assertGreater(separated["heterozygosity"]["overall"], 0.5)
        self.assertEqual(separated["heterozygosity_by_deme"], [0.0, 0.0])

    def test_untested_individuals_are_protected_and_cannot_breed(self):
        rng = random.Random(700)
        juvenile = Individual("untested", random_genome(rng, load_loci=0), age=0)
        config = {
            "ecology": {"adult_survival": 1.0, "selection_enabled": True, "max_age": 20},
            "biology": {"base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
        }
        population, _, children = reproduce_generation([[juvenile]], [3], 0, rng, config, 1)
        self.assertEqual(children, [])
        self.assertEqual(len(population[0]), 1)
        self.assertEqual(population[0][0].age, 1)

    def test_lone_obligate_outcrosser_does_not_self(self):
        rng = random.Random(701)
        adult_genome = random_genome(rng, load_loci=0)
        set_gene(adult_genome, "lh_selfing", 0.0)
        adult = Individual("lone", adult_genome, age=2, energy_history=[0.0], hands_history=[100])
        config = {
            "ecology": {"adult_survival": 1.0, "selection_enabled": False, "max_age": 20},
            "biology": {"base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
        }
        population, _, children = reproduce_generation([[adult]], [3], 0, rng, config, 1)
        self.assertEqual(children, [])
        self.assertEqual([item.id for item in population[0]], ["lone"])


if __name__ == "__main__":
    unittest.main()
