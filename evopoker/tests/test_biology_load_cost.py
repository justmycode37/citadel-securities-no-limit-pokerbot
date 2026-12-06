from __future__ import annotations

import random
import unittest
from unittest.mock import patch

from evopoker.biology.genetics import (
    GENES_BY_CHROMOSOME,
    Individual,
    load_fitness_multiplier,
    random_genome,
)
from evopoker.biology import population


def _set_gene(genome: dict, gene: str, value: float) -> None:
    for chromosome, names in GENES_BY_CHROMOSOME.items():
        if gene in names:
            index = names.index(gene)
            for homolog in genome["chromosomes"][chromosome]:
                homolog["alleles"][index]["value"] = value
            return
    raise AssertionError(f"unknown gene: {gene}")


def _individual(identifier: str, load: list[list[int]]) -> Individual:
    genome = random_genome(random.Random(1), load_loci=0)
    genome["load"] = [pair[:] for pair in load]
    _set_gene(genome, "lh_fecundity", 0.0)
    _set_gene(genome, "lh_selfing", 1.0)
    return Individual(
        identifier,
        genome,
        age=1,
        fitness=1.0,
        energy_history=[0.0],
        hands_history=[100],
    )


class _FixedRng:
    def __init__(self, value: float):
        self.value = value

    def random(self) -> float:
        return self.value


class BiologyLoadCostTests(unittest.TestCase):
    def test_load_fitness_multiplier_is_multiplicative_with_default_costs(self):
        genome = random_genome(random.Random(2), load_loci=0)
        genome["load"] = [[1, 1], [0, 1], [1, 0], [0, 0]]

        self.assertAlmostEqual(
            load_fitness_multiplier(genome),
            0.96 * 0.996**2,
        )
        self.assertEqual(
            load_fitness_multiplier({**genome, "load": []}),
            1.0,
        )

    def test_load_fitness_multiplier_accepts_configurable_cost_and_dominance(self):
        genome = random_genome(random.Random(3), load_loci=0)
        genome["load"] = [[1, 1], [0, 1], [1, 0]]

        self.assertAlmostEqual(
            load_fitness_multiplier(
                genome,
                homozygous_cost=0.5,
                heterozygous_dominance=0.25,
            ),
            0.5 * 0.875**2,
        )

    def test_reproduction_applies_configured_load_cost_to_survival_only_when_selected(self):
        loaded = _individual("loaded", [[1, 1]])
        biology = {
            "load_homozygous_selection_cost": 0.5,
            "load_heterozygous_dominance": 0.25,
            "base_mutation_rate": 0.0,
            "hybrid_incompatibility": 0.0,
        }
        common_ecology = {
            "adult_survival": 1.0,
            "senescence": 0.0,
            "max_age": 100,
            "fecundity_strength": 0.0,
        }

        selected, _, _ = population.reproduce_generation(
            [[loaded]], [1], 1, _FixedRng(0.75),
            {"biology": biology, "ecology": {**common_ecology, "selection_enabled": True}}, 1,
        )
        neutral, _, _ = population.reproduce_generation(
            [[loaded]], [1], 1, _FixedRng(0.75),
            {"biology": biology, "ecology": {**common_ecology, "selection_enabled": False}}, 1,
        )

        self.assertEqual(selected[0], [])
        self.assertEqual([item.id for item in neutral[0]], ["loaded"])

    def test_reproduction_applies_load_cost_to_fertility_only_when_selected(self):
        loaded = _individual("loaded", [[1, 1]])
        unburdened = _individual("unburdened", [[0, 0]])
        biology = {
            "load_homozygous_selection_cost": 0.5,
            "load_heterozygous_dominance": 0.25,
            "base_mutation_rate": 0.0,
            "hybrid_incompatibility": 0.0,
        }
        common_ecology = {
            "adult_survival": 1.0,
            "senescence": 0.0,
            "max_age": 100,
            "fecundity_strength": 0.0,
            "parent_selection_strength": 1.0,
        }

        def run(selection_enabled: bool) -> tuple[list[tuple[str, str]], list[list[float]]]:
            observed_weights: list[list[float]] = []

            def choose_highest_weight(items, weights, rng):
                observed_weights.append(list(weights))
                return items[max(range(len(weights)), key=weights.__getitem__)]

            def make_child(child_id, parent_a, parent_b, *args, **kwargs):
                return Individual(child_id, {}, parents=(parent_a.id, parent_b.id))

            with (
                patch.object(population, "_weighted_choice", side_effect=choose_highest_weight),
                patch.object(population, "make_offspring", side_effect=make_child),
            ):
                _, _, children = population.reproduce_generation(
                    [[loaded, unburdened]],
                    [4],
                    1,
                    _FixedRng(0.0),
                    {
                        "biology": biology,
                        "ecology": {**common_ecology, "selection_enabled": selection_enabled},
                    },
                    1,
                )
            return [child.parents for child in children], observed_weights

        selected_parents, selected_weights = run(selection_enabled=True)
        neutral_parents, neutral_weights = run(selection_enabled=False)

        self.assertEqual(selected_parents, [("unburdened", "unburdened")] * 2)
        self.assertEqual(neutral_parents, [("loaded", "loaded")] * 2)
        self.assertEqual(len(selected_weights), 2)
        self.assertEqual(len(neutral_weights), 2)
        for weights in selected_weights:
            self.assertAlmostEqual(weights[0] / weights[1], 0.5)
        for weights in neutral_weights:
            self.assertEqual(weights[0], weights[1])

    def test_unit_load_cost_removes_homozygotes_from_survival_and_mating(self):
        loaded = _individual("fully-loaded", [[1, 1]])
        unburdened = _individual("unburdened", [[0, 0]])
        biology = {
            "load_homozygous_selection_cost": 1.0,
            "load_heterozygous_dominance": 0.1,
            "base_mutation_rate": 0.0,
            "hybrid_incompatibility": 0.0,
        }
        ecology = {
            "selection_enabled": True, "adult_survival": 1.0,
            "senescence": 0.0, "max_age": 100,
            "fecundity_strength": 0.0,
        }

        survivors, _, _ = population.reproduce_generation(
            [[loaded]], [1], 1,
            _FixedRng(0.0),
            {"biology": biology, "ecology": ecology}, 1,
        )
        self.assertEqual(survivors[0], [])

        # A zero-fitness sole mate is unavailable instead of bypassing its load
        # weight through a one-candidate shortcut.
        self.assertIsNone(population.choose_mate(
            unburdened, [loaded], _FixedRng(0.0),
            selection_enabled=True,
            load_homozygous_cost=1.0,
            load_heterozygous_dominance=0.1,
        ))

        no_fertile_parent, _, children = population.reproduce_generation(
            [[loaded]], [2], 1,
            _FixedRng(0.0),
            {"biology": biology, "ecology": ecology}, 1,
        )
        self.assertEqual(no_fertile_parent[0], [])
        self.assertEqual(children, [])


if __name__ == "__main__":
    unittest.main()
