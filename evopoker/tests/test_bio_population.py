from __future__ import annotations

import hashlib
import random
import unittest
from unittest.mock import patch

from evopoker.biology.events import apply_events
from evopoker.biology.genetics import (
    CHROMOSOMES, GENES_BY_CHROMOSOME, STRATEGY_GENES, Individual, random_genome,
)
from evopoker.biology.metrics import _adjacent_strategy_locus_ld, snapshot_metrics
from evopoker.biology.population import choose_mate, migrate, reproduce_generation
from evopoker.tests.test_bio_arena import fake_play_table
from evopoker.playground import _reproduction_metrics, evolve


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
    def test_snapshot_marks_phase_and_reports_bounded_adjacent_locus_ld(self):
        rng = random.Random(689)
        individuals = []
        strategy = set(STRATEGY_GENES)
        for index in range(8):
            genome = random_genome(rng, load_loci=0)
            value = index / 7.0
            for chromosome, genes in GENES_BY_CHROMOSOME.items():
                for gene_index, gene in enumerate(genes):
                    if gene not in strategy:
                        continue
                    for homolog in genome["chromosomes"][chromosome]:
                        homolog["alleles"][gene_index]["value"] = value
            individuals.append(Individual(f"linked-{index}", genome, age=1))

        row = snapshot_metrics([individuals], 3, [8], {})
        self.assertEqual(row["population_snapshot_phase"], "pre_reproduction")
        ld = row["linkage_disequilibrium"]
        self.assertEqual(ld["sample_individual_count"], 8)
        self.assertEqual(ld["sample_individual_count_by_deme"], [8])
        self.assertEqual(ld["sample_deme_count"], 1)
        self.assertEqual(ld["minimum_deme_sample_size"], 8)
        self.assertGreater(ld["adjacent_strategy_locus_pair_count"], 0)
        self.assertAlmostEqual(ld["mean_abs_r"], 1.0)
        self.assertAlmostEqual(ld["mean_r_squared_corrected"], 0.875)
        four_demes = [[individuals[index]] * 48 for index in range(4)]
        stratified = _adjacent_strategy_locus_ld(four_demes)
        self.assertEqual(stratified["sample_individual_count"], 128)
        self.assertEqual(stratified["sample_individual_count_by_deme"], [32, 32, 32, 32])
        small_deme = _adjacent_strategy_locus_ld([individuals[:7], individuals], sample_limit=15)
        self.assertEqual(small_deme["sample_individual_count_by_deme"], [0, 8])
        self.assertEqual(small_deme["sample_individual_count"], 8)
        self.assertEqual(small_deme["sample_deme_count"], 1)

    def test_ld_uses_one_hash_selected_homolog_per_individual(self):
        chromosome = "preflop"
        left_gene, right_gene = GENES_BY_CHROMOSOME[chromosome][:2]
        left_index = GENES_BY_CHROMOSOME[chromosome].index(left_gene)
        right_index = GENES_BY_CHROMOSOME[chromosome].index(right_gene)
        individuals = []
        for index in range(8):
            genome = random_genome(random.Random(100 + index), load_loci=0)
            for name, genes in GENES_BY_CHROMOSOME.items():
                for gene_index, gene in enumerate(genes):
                    if gene in STRATEGY_GENES:
                        for homolog in genome["chromosomes"][name]:
                            homolog["alleles"][gene_index]["value"] = 0.5
            value = index / 7.0
            genome["chromosomes"][chromosome][0]["alleles"][left_index]["value"] = value
            genome["chromosomes"][chromosome][0]["alleles"][right_index]["value"] = value
            genome["chromosomes"][chromosome][1]["alleles"][left_index]["value"] = value
            genome["chromosomes"][chromosome][1]["alleles"][right_index]["value"] = 1.0 - value
            individuals.append(Individual(f"ld-{index}", genome))

        ld = _adjacent_strategy_locus_ld([individuals])

        self.assertEqual(ld["adjacent_strategy_locus_pair_count"], 1)
        self.assertEqual(ld["sample_individual_count"], 8)
        self.assertAlmostEqual(ld["mean_abs_r"], 0.7053180754140235)
        self.assertAlmostEqual(ld["mean_r_squared_corrected"], 0.3724735875057421)

    def test_pollen_discount_reduces_selfing_donors_and_zero_preserves_old_weights(self):
        from copy import deepcopy

        genome = random_genome(random.Random(690), load_loci=0)
        set_gene(genome, "lh_selfing", 0.0)
        parent = Individual("parent", deepcopy(genome), age=1)
        outcrossing_donor = Individual("outcrossing", deepcopy(genome), age=1)
        selfing_donor_genome = deepcopy(genome)
        set_gene(selfing_donor_genome, "lh_selfing", 0.8)
        selfing_donor = Individual("selfing", selfing_donor_genome, age=1)

        with patch("evopoker.biology.population._weighted_choice", return_value=outcrossing_donor) as choice:
            choose_mate(
                parent, [outcrossing_donor, selfing_donor], random.Random(691),
                selection_enabled=True, pollen_discount=0.5,
            )
            discounted_weights = choice.call_args.args[1]
        self.assertAlmostEqual(discounted_weights[1] / discounted_weights[0], 0.6)

        with patch("evopoker.biology.population._weighted_choice", return_value=outcrossing_donor) as choice:
            choose_mate(
                parent, [outcrossing_donor, selfing_donor], random.Random(691),
                selection_enabled=True, pollen_discount=0.0,
            )
            old_weights = choice.call_args.args[1]
        self.assertAlmostEqual(old_weights[1] / old_weights[0], 1.0)

        with patch("evopoker.biology.population._weighted_choice", return_value=outcrossing_donor) as choice:
            choose_mate(
                parent, [outcrossing_donor, selfing_donor], random.Random(691),
                selection_enabled=False, pollen_discount=0.5,
            )
            neutral_weights = choice.call_args.args[1]
        self.assertAlmostEqual(neutral_weights[1] / neutral_weights[0], 1.0)

    def test_zero_weight_pollen_donor_cannot_be_selected_at_zero_rng_value(self):
        from copy import deepcopy

        class ZeroRandom(random.Random):
            def random(self):
                return 0.0

        genome = random_genome(random.Random(694), load_loci=0)
        parent = Individual("parent", deepcopy(genome), age=1)
        selfing_genome = deepcopy(genome)
        set_gene(selfing_genome, "lh_selfing", 1.0)
        selfing_donor = Individual("selfing", selfing_genome, age=1)
        outcrossing_genome = deepcopy(genome)
        set_gene(outcrossing_genome, "lh_selfing", 0.0)
        outcrossing_donor = Individual("outcrossing", outcrossing_genome, age=1)

        selected = choose_mate(
            parent, [selfing_donor, outcrossing_donor], ZeroRandom(695),
            pollen_discount=1.0,
        )

        self.assertIs(selected, outcrossing_donor)

    def test_no_eligible_pollen_is_counted_once_per_failed_outcross(self):
        class SequenceRandom(random.Random):
            def __init__(self):
                super().__init__(696)
                self.values = iter([0.0, 0.0, 0.0, 0.9, 0.9])

            def random(self):
                value = next(self.values, None)
                return super().random() if value is None else value

        adults = []
        for identifier in ("first", "second"):
            genome = random_genome(random.Random(697), load_loci=0)
            set_gene(genome, "lh_selfing", 1.0)
            adults.append(Individual(
                identifier, genome, age=1, birth_generation=0,
                energy_history=[0.0], hands_history=[100],
            ))
        diagnostics = {}
        config = {
            "ecology": {
                "selection_enabled": True, "adult_survival": 1.0,
                "max_age": 10, "mating_attempts": 3,
            },
            "biology": {
                "base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0,
                "pollen_discount": 1.0,
            },
        }

        _, _, children = reproduce_generation(
            [adults], [3], 1, SequenceRandom(), config, 2,
            reproduction_diagnostics=diagnostics,
        )

        self.assertEqual(children, [])
        self.assertEqual(diagnostics["outcross_attempts"], 1)
        self.assertEqual(diagnostics["outcross_failures"], 1)
        self.assertEqual(diagnostics["outcross_no_eligible_donor_count"], 1)

    def test_failed_outcross_falls_back_to_selfing_or_is_logged_as_failed(self):
        class SequenceRandom(random.Random):
            def __init__(self, values):
                super().__init__(692)
                self.values = iter(values)

            def random(self):
                value = next(self.values, None)
                return super().random() if value is None else value

        def run(values, selfing_fallback):
            genome = random_genome(random.Random(693), load_loci=0)
            set_gene(genome, "lh_selfing", 1.0)
            adult = Individual(
                "singleton", genome, age=1, birth_generation=0,
                energy_history=[0.0], hands_history=[100],
            )
            diagnostics = {}
            config = {
                "ecology": {"selection_enabled": False, "adult_survival": 1.0, "max_age": 10},
                "biology": {
                    "base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0,
                    "selfing_fallback": selfing_fallback,
                },
            }
            population, _, children = reproduce_generation(
                [[adult]], [2], 1, SequenceRandom(values), config, 1,
                reproduction_diagnostics=diagnostics,
            )
            return population, children, diagnostics

        population, children, diagnostics = run([0.9, 0.9, 0.9, 0.1], selfing_fallback=True)
        self.assertEqual([child.birth_mode for child in children], ["selfed"])
        metrics = _reproduction_metrics(
            [{"individual": "singleton", "deme": 0, "species": "unassigned",
              "poker_score": 0.0, "fecundity": 0.5, "selfing": 1.0, "age": 1.0}],
            children, diagnostics,
        )
        self.assertEqual(metrics["outcross_attempts"], 1)
        self.assertEqual(metrics["outcross_failures"], 1)
        self.assertEqual(metrics["outcross_fallback_selfing_count"], 1)
        self.assertEqual(metrics["outcross_failed_reproduction_count"], 0)
        self.assertEqual(metrics["recombination_diagnostics"]["gamete_count"], 2)
        self.assertEqual(
            set(metrics["recombination_diagnostics"]["mean_realized_homolog_switches_by_chromosome"]),
            set(CHROMOSOMES),
        )
        self.assertEqual(len(population[0]), 2)

        _, children, failed_diagnostics = run([0.9, 0.9, 0.9, 0.9], selfing_fallback=True)
        self.assertEqual(children, [])
        self.assertEqual(failed_diagnostics["outcross_failed_reproduction_count"], 1)

    def test_zero_pollen_discount_without_fallback_matches_v9_reproduction_fixture(self):
        adults = []
        for index, seed in enumerate((811, 812, 813)):
            genome = random_genome(random.Random(seed), load_loci=0)
            set_gene(genome, "lh_selfing", 1.0)
            set_gene(genome, "lh_recombination", 0.0)
            set_gene(genome, "lh_mutation_rate", 0.0)
            adults.append(Individual(
                f"v9-parent-{index}", genome, age=1, birth_generation=0, deme=0,
                fitness=1.0, energy=0.0, energy_history=[0.0], hands_history=[100],
            ))
        demes = [adults[:2], adults[2:]]
        rng = random.Random(90210)
        diagnostics = {}
        config = {
            "ecology": {
                "selection_enabled": True, "adult_survival": 1.0, "senescence": 0.0,
                "max_age": 100, "mating_attempts": 3,
            },
            "biology": {
                "pollen_discount": 0.0, "selfing_fallback": False,
                "base_mutation_rate": 0.0, "hybrid_incompatibility": 1_000_000.0,
            },
        }

        population, next_id, children = reproduce_generation(
            demes, [5, 4], 1, rng, config, 3,
            reproduction_diagnostics=diagnostics,
        )

        self.assertEqual(
            [[individual.id for individual in deme] for deme in population],
            [["v9-parent-0", "v9-parent-1", "i000000003", "i000000004"],
             ["v9-parent-2", "i000000005", "i000000006"]],
        )
        self.assertEqual(next_id, 7)
        self.assertEqual(
            [(child.id, child.parents, child.birth_mode) for child in children],
            [("i000000003", ("v9-parent-1", "v9-parent-1"), "selfed"),
             ("i000000004", ("v9-parent-0", "v9-parent-0"), "selfed"),
             ("i000000005", ("v9-parent-2", "v9-parent-2"), "selfed"),
             ("i000000006", ("v9-parent-2", "v9-parent-2"), "selfed")],
        )
        self.assertEqual(diagnostics["outcross_failures"], 2)
        self.assertEqual(diagnostics["outcross_failed_reproduction_count"], 2)
        self.assertGreater(diagnostics["outcross_mate_rejections"], 0)
        self.assertEqual(diagnostics["outcross_no_mate_count"], 1)
        # The parentage fixture and digest were captured from ae8dec1's
        # reproduce_generation; the digest covers the complete Random state.
        self.assertEqual(
            hashlib.sha256(repr(rng.getstate()).encode("utf-8")).hexdigest(),
            "3bcdc36ba942171ced8e7227ca19dd528afa0305aea279499a9e6b6fe6a145d8",
        )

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
            "biology": {
                "load_loci": 4, "base_mutation_rate": 0.0,
                "hybrid_incompatibility": 0.0, "pollen_discount": 0.0,
            },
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
