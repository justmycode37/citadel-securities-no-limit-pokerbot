from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evopoker.biology.genetics import Individual, mutation_multiplier, random_genome
from evopoker.biology.population import migrate, reproduce_generation, shrunk_bb_per_100
from evopoker.playground import (
    _atomic_checkpoint, _individual_combined_score, _reproduction_metrics,
    _selection_parent_snapshot, _write_json_atomic,
    evolve, play_season, resume_run,
)
from evopoker.tests.test_bio_arena import FakeTableResult, fake_play_table


def _set_gene(genome, gene: str, value: float) -> None:
    from evopoker.biology.genetics import GENE_LOCATIONS

    chrom, index = GENE_LOCATIONS[gene]
    for homolog in genome["chromosomes"][chrom]:
        homolog["alleles"][index]["value"] = value


def _empty_founders(path: Path) -> str:
    path.mkdir()
    return str(path)


def _lifetime_gametes_by_fecundity(seed: int, fecundity_strength: float, group_size: int = 24):
    """Run fixed neutral cohorts through the production survival/mating path."""
    rng = random.Random(seed)
    fecundities = (0.0, 0.5, 1.0)
    population = []
    cohort_ids: dict[str, float] = {}
    for fecundity in fecundities:
        for index in range(group_size):
            genome = random_genome(rng, load_loci=0)
            for gene, value in (
                ("lh_fecundity", fecundity), ("lh_selfing", 0.0),
                ("lh_choosiness", 0.0), ("lh_assortative", 0.5),
            ):
                _set_gene(genome, gene, value)
            individual_id = f"cohort-{fecundity}-{index}"
            cohort_ids[individual_id] = fecundity
            population.append(Individual(
                individual_id, genome, age=1, birth_generation=0,
                energy_history=[0.0], hands_history=[100],
            ))

    initial_ids = set(cohort_ids)
    gametes = {fecundity: 0 for fecundity in fecundities}
    living_seasons = {fecundity: 0 for fecundity in fecundities}
    capacity = len(population)
    config = {
        "ecology": {
            "selection_enabled": True, "parent_selection_strength": 0.0,
            "adult_survival": 0.78, "senescence": 0.09, "max_age": 8,
            "fecundity_strength": fecundity_strength,
        },
        "biology": {"base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
    }
    next_id = 1_000_000
    for generation in range(80):
        for individual in population:
            if individual.age >= 1:
                # Neutral poker fitness, with the same season exposure for all.
                individual.energy_history = [0.0]
                individual.hands_history = [100]
            else:
                # Newborns are unplayed in their protected first season.
                individual.energy_history = []
                individual.hands_history = []
            if individual.id in initial_ids:
                living_seasons[cohort_ids[individual.id]] += 1
        next_population, next_id, children = reproduce_generation(
            [population], [capacity], generation, rng, config, next_id,
        )
        for child in children:
            for parent_id in child.parents:
                if parent_id in initial_ids:
                    gametes[cohort_ids[parent_id]] += 1
        population = next_population[0]
        if not any(individual.id in initial_ids for individual in population):
            break

    return {
        fecundity: (gametes[fecundity] / group_size, living_seasons[fecundity] / group_size)
        for fecundity in fecundities
    }


class BiologyReviewFixTests(unittest.TestCase):
    def test_combined_score_is_neutral_when_only_available_component_has_zero_weight(self):
        individual = Individual(
            "zero-weight", random_genome(random.Random(2400), load_loci=0),
            energy_history=[125.0], hands_history=[100],
        )
        score = _individual_combined_score(individual, {
            "within_deme_fitness_weight": 0.0,
            "duplicate_fitness_weight": 0.85,
        })
        self.assertEqual(score, 0.0)
        self.assertEqual(_individual_combined_score(individual, {"selection_enabled": False}), 0.0)

    def test_default_poker_prior_keeps_empirical_bayes_signal_material(self):
        config = json.loads(Path("evopoker/configs/default.json").read_text(encoding="utf-8"))
        ecology = config["ecology"]
        raw_score = 15.0
        observed = shrunk_bb_per_100(
            [raw_score * 3], [300], ecology["selection_prior_variance"],
            ecology["selection_noise_sd_per_200_hands"],
        )
        self.assertGreater(observed / raw_score, 0.5)
        self.assertLess(observed / raw_score, 1.0)

    def test_fecundity_calibration_counts_both_gametes_over_real_lifetimes(self):
        config = json.loads(Path("evopoker/configs/default.json").read_text(encoding="utf-8"))
        trials = [
            _lifetime_gametes_by_fecundity(seed, config["ecology"]["fecundity_strength"])
            for seed in (2401, 2402, 2403, 2404)
        ]
        gametes = {
            fecundity: sum(trial[fecundity][0] for trial in trials) / len(trials)
            for fecundity in (0.0, 0.5, 1.0)
        }
        lifetimes = {
            fecundity: sum(trial[fecundity][1] for trial in trials) / len(trials)
            for fecundity in (0.0, 0.5, 1.0)
        }

        self.assertLess(max(gametes.values()) / min(gametes.values()), 1.2, gametes)
        self.assertGreater(lifetimes[0.0], lifetimes[1.0], lifetimes)
        self.assertGreater(gametes[1.0] / lifetimes[1.0], gametes[0.0] / lifetimes[0.0], gametes)

    def test_unplayed_individual_gets_one_protected_season_then_normal_mortality(self):
        rng = random.Random(0)
        unplayed = Individual("stranded", random_genome(rng, load_loci=0), age=3, birth_generation=4)
        config = {
            "ecology": {"adult_survival": 0.0, "selection_enabled": False, "max_age": 2},
            "biology": {"base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
        }
        protected, _, children = reproduce_generation([[unplayed]], [1], 4, rng, config, 1)
        self.assertEqual(children, [])
        self.assertEqual([item.id for item in protected[0]], ["stranded"])
        self.assertEqual(protected[0][0].age, 4)
        expired, _, children = reproduce_generation(protected, [1], 5, rng, config, 1)
        self.assertEqual(children, [])
        self.assertEqual(expired, [[]])

    def test_lone_unplayed_adult_gets_no_baseline_when_fraction_is_zero(self):
        individual = Individual("alone", random_genome(random.Random(4), load_loci=0), age=2)
        accounting = play_season(
            [[individual]], {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 6},
            {"baseline_zoo": ["nit"], "baseline_table_fraction": 0.0,
             "tables_per_individual_per_season": 1, "selection_enabled": False},
            random.Random(5), fake_play_table, workers=1,
        )
        self.assertEqual(accounting["baseline_bots"]["seats"], 0)
        self.assertEqual(accounting["baseline_bots"]["net_bb"], 0.0)
        self.assertEqual(individual.hands_history, [])

    def test_full_deme_migration_logs_intended_paired_replacement(self):
        class OneWayProposalRandom:
            def __init__(self):
                self.trials = iter((0.1, 0.9))

            def shuffle(self, values):
                return None

            def random(self):
                return next(self.trials)

            def choice(self, values):
                return values[0]

        rng = random.Random(8)
        demes = [
            [Individual("traveler", random_genome(rng, load_loci=0), age=1, deme=0)],
            [Individual("resident", random_genome(rng, load_loci=0), age=1, deme=1)],
        ]
        proposals = []
        moves = migrate(
            demes, 0.5, "island", OneWayProposalRandom(), [1, 1], proposal_sink=proposals,
        )
        self.assertEqual({row["individual"] for row in moves}, {"traveler", "resident"})
        self.assertEqual([len(deme) for deme in demes], [1, 1])
        self.assertEqual([deme[0].id for deme in demes], ["resident", "traveler"])
        self.assertEqual(moves[1]["exchange_displacement"], True)
        self.assertEqual(proposals, [{"individual": "traveler", "from": 0, "to": 1, "realized": True}])

    def test_energy_accounting_reports_baseline_and_visitor_exposures(self):
        class VisitorRandom(random.Random):
            def __init__(self):
                super().__init__(0)
                self.visitor_choices = iter((0, 1, 0))

            def shuffle(self, values):
                return None

            def random(self):
                return 0.0

            def randrange(self, stop):
                return next(self.visitor_choices) % stop

        def accounting_table(seats, hands, climate, seed):
            result = [1.0 if seat["kind"] == "genome" else -5.0 for seat in seats]
            if all(seat["kind"] == "genome" for seat in seats):
                result = [1.0, -1.0]
            return FakeTableResult(result, hands, [{} for _ in seats])

        demes = [
            [Individual(f"d{deme}-{index}", random_genome(random.Random(deme * 10 + index), load_loci=0), age=2, deme=deme) for index in range(2)]
            for deme in range(3)
        ]
        accounting = play_season(
            demes, {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 2},
            {"baseline_zoo": [], "baseline_table_fraction": 0.0,
             "tables_per_individual_per_season": 1, "hands_per_table": 10,
             "cross_deme_visitor_rate": 1.0, "selection_enabled": False},
            VisitorRandom(), accounting_table, workers=1,
        )
        self.assertGreater(accounting["by_exposure"]["visitor"]["participation"], 0)
        self.assertIsNotNone(accounting["by_exposure"]["visitor"]["bb_per_100"])

        five = [Individual(f"baseline-{index}", random_genome(random.Random(index), load_loci=0), age=2, deme=0) for index in range(5)]
        baseline = play_season(
            [five], {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 6},
            {"baseline_zoo": ["nit"], "baseline_table_fraction": 1.0,
             "tables_per_individual_per_season": 1, "hands_per_table": 100,
             "selection_enabled": False},
            random.Random(77), accounting_table, workers=1,
        )
        self.assertEqual(baseline["baseline_bots"]["seats"], 1)
        self.assertEqual(baseline["baseline_bots"]["net_bb"], -5.0)
        self.assertEqual(baseline["by_exposure"]["home_deme"]["bb_per_100"], 1.0)

    def test_generation_logs_selection_differentials_parentage_and_mating_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "seed": 671, "generations": 1,
                "population": {"demes": 2, "capacity": 6},
                "demes": [{"name": "a", "founder_authors": []}, {"name": "b", "founder_authors": []}],
                "founders": {"directory": _empty_founders(root / "founders")},
                "climate": {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 3},
                "biology": {"load_loci": 0, "base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
                "ecology": {"hands_per_table": 10, "tables_per_individual_per_season": 1,
                            "selection_enabled": False, "adult_survival": 0.9, "senescence": 0.0,
                            "max_age": 100, "baseline_table_fraction": 0.0, "baseline_zoo": [],
                            "cross_deme_visitor_rate": 0.0},
                "migration": {"model": "island", "rate": 1.0},
                "runtime": {"workers": 1}, "fossil_count": 0, "events": {},
            }
            run = evolve(config, root / "run", play_table=fake_play_table)
            row = json.loads((run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(set(row["selection_differentials"]), {
            "parent_count", "covariance_offspring_count_poker_score", "covariance_offspring_count_fecundity",
            "covariance_offspring_count_selfing", "covariance_offspring_count_age",
            "covariance_offspring_count_load_homozygous_loci",
            "covariance_offspring_count_load_heterozygous_loci",
            "covariance_offspring_count_expressed_mutation_rate",
        })
        self.assertEqual(
            sum(item["offspring_count"] for item in row["offspring_counts_by_parent"]),
            2 * row["offspring_count"],
        )
        self.assertEqual(sum(row["offspring_count_distribution"].values()), row["selection_differentials"]["parent_count"])
        self.assertGreaterEqual(row["selfed_offspring_fraction"], 0.0)
        self.assertLessEqual(row["selfed_offspring_fraction"], 1.0)
        self.assertEqual(row["population_snapshot_phase"], "pre_reproduction")
        self.assertIn("outcross_failures", row)
        self.assertIn("outcross_fallback_selfing_count", row)
        self.assertIn("recombination_diagnostics", row)
        self.assertEqual(row["effective_fitness_settings"]["pollen_discount"], 0.0)
        self.assertIn("gradient_condition_number_design", row)
        self.assertIn("gradient_unstable", row)
        self.assertIn("within_deme_mating_success", row["reproductive_compatibility"])
        self.assertIn("between_deme_mating_success", row["reproductive_compatibility"])
        self.assertIn("cross_species_offspring_count", row["realized_parentage"])
        self.assertIn("migration_proposal_count", row)
        self.assertEqual(set(row["standardized_selection_gradients"]) - {"pooled_deme_count", "response"}, {
            "poker_score", "fecundity", "selfing", "age",
            "load_homozygous_loci", "load_heterozygous_loci", "expressed_mutation_rate",
        })

    def test_load_and_mutation_predictors_use_expressed_values_and_realized_gametes(self):
        first_genome = random_genome(random.Random(701), load_loci=0)
        second_genome = random_genome(random.Random(702), load_loci=0)
        _set_gene(first_genome, "lh_mutation_rate", 0.8)
        _set_gene(second_genome, "lh_mutation_rate", 0.2)
        first_genome["load"] = [[1, 1], [0, 1]]
        second_genome["load"] = [[0, 0], [0, 0]]
        first = Individual("load-high", first_genome, age=2, deme=0)
        second = Individual("load-low", second_genome, age=2, deme=0)

        snapshot = _selection_parent_snapshot(
            [[first, second]], {}, {"base_mutation_rate": 0.001}, mutagen_multiplier=4.0,
        )
        by_id = {row["individual"]: row for row in snapshot}
        self.assertEqual(by_id["load-high"]["load_homozygous_loci"], 1.0)
        self.assertEqual(by_id["load-low"]["load_homozygous_loci"], 0.0)
        self.assertEqual(by_id["load-high"]["load_heterozygous_loci"], 1.0)
        self.assertEqual(by_id["load-low"]["load_heterozygous_loci"], 0.0)
        self.assertAlmostEqual(
            by_id["load-high"]["expressed_mutation_rate"],
            0.001 * mutation_multiplier(first_genome) * 4.0,
        )
        self.assertAlmostEqual(
            by_id["load-low"]["expressed_mutation_rate"],
            0.001 * mutation_multiplier(second_genome) * 4.0,
        )

        children = [
            Individual("gamete-child-a", random_genome(random.Random(703), 0), parents=("load-high", "load-high")),
            Individual("gamete-child-b", random_genome(random.Random(704), 0), parents=("load-high", "load-low")),
        ]
        metrics = _reproduction_metrics(snapshot, children)
        differentials = metrics["selection_differentials"]
        self.assertAlmostEqual(differentials["covariance_offspring_count_load_homozygous_loci"], 0.5)
        self.assertAlmostEqual(differentials["covariance_offspring_count_load_heterozygous_loci"], 0.5)
        expected_rate_covariance = (
            by_id["load-high"]["expressed_mutation_rate"]
            - by_id["load-low"]["expressed_mutation_rate"]
        ) / 2.0
        self.assertAlmostEqual(
            differentials["covariance_offspring_count_expressed_mutation_rate"],
            expected_rate_covariance,
        )

    def test_selfed_offspring_contributes_two_gametes_to_selection_gradients(self):
        rng = random.Random(2410)
        parent_snapshot = [
            {"individual": "a", "deme": 0, "species": "sp00000000", "poker_score": 0.0,
             "fecundity": 0.0, "selfing": 0.0, "age": 1.0},
            {"individual": "b", "deme": 0, "species": "sp00000000", "poker_score": 1.0,
             "fecundity": 1.0, "selfing": 1.0, "age": 2.0},
        ]
        selfed_child = Individual(
            "selfed-child", random_genome(rng, load_loci=0), birth_generation=1,
            parents=("a", "a"), birth_mode="selfed",
        )

        metrics = _reproduction_metrics(parent_snapshot, [selfed_child])

        self.assertEqual(metrics["selfed_offspring_count"], 1)
        self.assertEqual(
            sum(row["offspring_count"] for row in metrics["offspring_counts_by_parent"]), 2,
        )
        gradients = metrics["standardized_selection_gradients"]
        self.assertEqual(gradients["pooled_deme_count"], 1)
        self.assertIsNone(gradients["poker_score"])
        self.assertIsNone(gradients["fecundity"])
        self.assertIsNone(gradients["selfing"])
        self.assertIsNone(gradients["age"])
        self.assertTrue(metrics["standardized_selection_gradient_diagnostics"]["rank_deficient"])

    def test_rank_deficient_gradients_keep_estimable_partial_coefficient(self):
        rng = random.Random(2411)
        scores = [0.0, 0.0, 1.0, 1.0, 2.0]
        parent_snapshot = [
            {"individual": identifier, "deme": 0, "species": "sp00000000",
             "poker_score": score, "fecundity": score, "selfing": 0.5,
             "age": float(index + 1)}
            for index, (identifier, score) in enumerate(zip("abcde", scores))
        ]
        # Poker score and fecundity are perfectly collinear, while the realized
        # gamete response makes age's partial coefficient differ from its marginal differential.
        pairs = [("a", "c"), ("b", "c"), ("c", "d"), ("c", "e"), ("e", "e")]
        children = [
            Individual(f"rank-child-{index}", random_genome(rng, 0), parents=parents)
            for index, parents in enumerate(pairs)
        ]

        metrics = _reproduction_metrics(parent_snapshot, children)

        gradients = metrics["standardized_selection_gradients"]
        self.assertIsNone(gradients["poker_score"])
        self.assertIsNone(gradients["fecundity"])
        self.assertIsNone(gradients["selfing"])
        self.assertIsNotNone(gradients["age"])
        self.assertAlmostEqual(gradients["age"], -0.8956685895029605)
        self.assertNotAlmostEqual(
            gradients["age"], metrics["standardized_selection_differentials"]["age"],
        )
        diagnostics = metrics["standardized_selection_gradient_diagnostics"]
        self.assertTrue(diagnostics["rank_deficient"])
        self.assertEqual(diagnostics["unidentifiable_predictors"], ["poker_score", "fecundity", "selfing"])

    def test_near_collinear_full_rank_gradients_report_unstable_conditioning(self):
        rng = random.Random(2412)
        parent_snapshot = [
            {"individual": str(index), "deme": 0, "species": "sp00000000",
             "poker_score": float(index),
             "fecundity": float(index) + (0.0001 if index % 2 else 0.0),
             "selfing": 0.5, "age": 1.0}
            for index in range(8)
        ]
        children = [
            Individual(f"condition-child-{index}", random_genome(rng, 0), parents=(str(index), str(index)))
            for index in range(8)
        ]

        metrics = _reproduction_metrics(parent_snapshot, children)

        diagnostics = metrics["standardized_selection_gradient_diagnostics"]
        self.assertFalse(diagnostics["rank_deficient"])
        self.assertGreater(metrics["gradient_condition_number_design"], 30.0)
        self.assertEqual(
            diagnostics["gradient_condition_number_definition"],
            "kappa(X) = sqrt(lambda_max(X'X) / lambda_min(X'X))",
        )
        self.assertEqual(diagnostics["gradient_unstable_condition_threshold_design"], 30.0)
        self.assertTrue(metrics["gradient_unstable"])

    def test_resume_uses_checkpoint_when_run_metadata_has_uncommitted_mutable_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "seed": 812, "generations": 1,
                "population": {"demes": 1, "capacity": 6},
                "demes": [{"name": "a", "founder_authors": []}],
                "founders": {"directory": _empty_founders(root / "founders")},
                "climate": {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 3},
                "biology": {"load_loci": 0, "base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
                "ecology": {"hands_per_table": 5, "selection_enabled": False,
                            "adult_survival": 0.9, "senescence": 0.0, "max_age": 100,
                            "baseline_table_fraction": 0.0, "baseline_zoo": []},
                "migration": {"rate": 0.0}, "runtime": {"workers": 1},
                "fossil_count": 0, "events": {},
            }
            run = evolve(config, root / "run", play_table=fake_play_table)
            metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
            metadata["config"]["generations"] = 5
            metadata["config"].setdefault("runtime", {})["workers"] = 2
            (run / "run.json").write_text(json.dumps(metadata), encoding="utf-8")

            resume_run(run, generations=2, workers=1, play_table=fake_play_table)
            restored = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(restored["config"]["generations"], 2)
            self.assertEqual(restored["config"]["runtime"]["workers"], 1)
            self.assertEqual(len((run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()), 2)

    def test_resume_recovers_missing_or_malformed_metadata_and_rejects_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            founders = root / "founders"
            founders.mkdir()
            config = {
                "seed": 2491, "generations": 1,
                "population": {"demes": 1, "capacity": 6},
                "demes": [{"name": "a", "founder_authors": []}],
                "founders": {"directory": str(founders)},
                "climate": {"stack_bb": 25.0, "ante_bb": 0.0, "table_size": 3},
                "biology": {"load_loci": 0, "base_mutation_rate": 0.0, "hybrid_incompatibility": 0.0},
                "ecology": {"hands_per_table": 5, "selection_enabled": False,
                            "adult_survival": 0.9, "senescence": 0.0, "max_age": 100,
                            "baseline_table_fraction": 0.0, "baseline_zoo": []},
                "migration": {"rate": 0.0}, "runtime": {"workers": 1},
                "fossil_count": 0, "events": {},
            }
            run = evolve(config, root / "run", play_table=fake_play_table)
            metadata_path = run / "run.json"
            metadata_path.unlink()
            resume_run(run, generations=2, workers=1, play_table=fake_play_table)
            restored = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(restored["seed"], config["seed"])
            self.assertEqual(restored["config"]["generations"], 2)

            metadata_path.write_text("{bad json", encoding="utf-8")
            resume_run(run, generations=3, workers=1, play_table=fake_play_table)
            restored = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(restored["config"]["generations"], 3)
            metrics_path = run / "metrics.jsonl"
            before = metrics_path.read_bytes()

            restored["config"]["climate"]["stack_bb"] = 999.0
            metadata_path.write_text(json.dumps(restored), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "conflicts with checkpoint run identity"):
                resume_run(run, play_table=fake_play_table)
            self.assertEqual(metrics_path.read_bytes(), before)

    def test_atomic_replacements_fsync_parent_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with patch("evopoker.playground._fsync_directory") as fsync_directory:
                _write_json_atomic(directory / "run.json", {"seed": 1})
                _atomic_checkpoint(directory / "checkpoint.pkl", {"version": 1})

            self.assertEqual(fsync_directory.call_count, 2)
            self.assertEqual([call.args[0] for call in fsync_directory.call_args_list], [directory, directory])


if __name__ == "__main__":
    unittest.main()
