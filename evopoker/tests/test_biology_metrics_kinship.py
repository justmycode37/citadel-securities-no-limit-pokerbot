from __future__ import annotations

import random
import unittest

from evopoker.biology.genetics import (
    Individual, attach_kinship_matrix, clone_individual, initialize_kinship_matrix,
    make_offspring, prune_kinship_matrix, random_genome, reconstruct_kinship_matrix,
)
from evopoker.biology.metrics import snapshot_metrics
from evopoker.playground import _reproduction_metrics


class KinshipMetricsTests(unittest.TestCase):
    def test_selfed_siblings_and_clones_use_parent_kinship(self):
        rng = random.Random(771)
        source = Individual("source", random_genome(rng, load_loci=0))
        matrix = initialize_kinship_matrix([source])

        first = make_offspring("first", source, source, rng, 1, 0, 0.0)
        second = make_offspring("second", source, source, rng, 1, 0, 0.0)
        self.assertAlmostEqual(first.pedigree_inbreeding, 0.5)
        self.assertAlmostEqual(second.pedigree_inbreeding, 0.5)
        self.assertAlmostEqual(matrix[first.id][second.id], 0.5)

        inbred_cross = make_offspring("cross", first, second, rng, 2, 0, 0.0)
        self.assertAlmostEqual(inbred_cross.pedigree_inbreeding, 0.5)

        clone = clone_individual(source, "clone", 1, 0)
        self.assertAlmostEqual(matrix[clone.id][source.id], matrix[source.id][source.id])
        clone_cross = make_offspring("clone-cross", source, clone, rng, 2, 0, 0.0)
        self.assertAlmostEqual(clone_cross.pedigree_inbreeding, 0.5)

        # Direct genetics callers without a run checkpoint still get the exact
        # common-selfed-parent and source/clone cases from their recorded pedigree.
        standalone = Individual("standalone", random_genome(rng, load_loci=0))
        standalone_a = make_offspring("standalone-a", standalone, standalone, rng, 1, 0, 0.0)
        standalone_b = make_offspring("standalone-b", standalone, standalone, rng, 1, 0, 0.0)
        self.assertAlmostEqual(
            make_offspring("standalone-cross", standalone_a, standalone_b, rng, 2, 0, 0.0).pedigree_inbreeding,
            0.5,
        )
        standalone_clone = clone_individual(standalone, "standalone-clone", 1, 0)
        self.assertAlmostEqual(
            make_offspring("standalone-clone-cross", standalone, standalone_clone, rng, 2, 0, 0.0).pedigree_inbreeding,
            0.5,
        )
        clone_a = clone_individual(standalone, "standalone-clone-a", 1, 0)
        clone_b = clone_individual(standalone, "standalone-clone-b", 1, 0)
        self.assertAlmostEqual(
            make_offspring("standalone-clone-crosses", clone_a, clone_b, rng, 2, 0, 0.0).pedigree_inbreeding,
            0.5,
        )

        immigrant = Individual("immigrant", random_genome(rng, load_loci=0), birth_mode="immigrant")
        attach_kinship_matrix([immigrant], matrix)
        self.assertAlmostEqual(matrix[source.id][immigrant.id], 0.0)
        self.assertAlmostEqual(matrix[immigrant.id][immigrant.id], 0.5)

    def test_joint_gradients_differ_from_marginal_differentials(self):
        rng = random.Random(772)
        values = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 2.0)]
        snapshot = [
            {"individual": name, "deme": 0, "species": "sp00000000",
             "poker_score": x, "fecundity": y, "selfing": 0.0, "age": 1.0}
            for name, (x, y) in zip("abcd", values)
        ]
        # Gamete counts are 0, 1, 2, 3: the ordered response correlates with
        # both traits, which themselves are correlated.
        children = [
            Individual("child-1", random_genome(rng, 0), parents=("b", "d")),
            Individual("child-2", random_genome(rng, 0), parents=("c", "d")),
            Individual("child-3", random_genome(rng, 0), parents=("c", "d")),
        ]

        metrics = _reproduction_metrics(snapshot, children)
        gradients = metrics["standardized_selection_gradients"]
        differentials = metrics["standardized_selection_differentials"]

        self.assertAlmostEqual(gradients["poker_score"], 1.0 / 3.0)
        self.assertAlmostEqual(gradients["fecundity"], 2 ** 0.5 / 3.0)
        self.assertAlmostEqual(differentials["poker_score"], 2.0 / 3.0)
        self.assertAlmostEqual(differentials["fecundity"], 2 ** 0.5 / 2.0)
        self.assertFalse(metrics["standardized_selection_gradient_diagnostics"]["rank_deficient"])

    def test_metrics_explain_legacy_unrelated_fallback(self):
        individual = Individual("x", random_genome(random.Random(773), 0))
        row = snapshot_metrics([[individual]], 0, [1], {}, legacy_kinship_assumed_unrelated_count=1)
        self.assertEqual(row["legacy_kinship_assumed_unrelated_count"], 1)
        self.assertIn("treated as unrelated", row["kinship_note"])

    def test_legacy_roots_and_copied_immigrants_reconstruct_consistently(self):
        rng = random.Random(774)
        seed = Individual("seed", random_genome(rng, 0), birth_generation=0, parents=("template", "template"), birth_mode="unknown")
        source = Individual("source", random_genome(rng, 0), birth_generation=0, birth_mode="founder")
        imported = Individual("imported", random_genome(rng, 0), birth_generation=1, parents=("source", "source"), birth_mode="immigrant")
        fresh = Individual("fresh", random_genome(rng, 0), birth_generation=1, parents=(None, None), birth_mode="immigrant")
        records = {
            "seed": {"id": "seed", "birth_generation": 0, "parents": ["template", "template"], "pedigree_inbreeding": 0.0},
            "source": {"id": "source", "birth_generation": 0, "parents": [None, None], "birth_mode": "founder", "pedigree_inbreeding": 0.0},
            "imported": {"id": "imported", "birth_generation": 1, "parents": ["source", "source"], "birth_mode": "immigrant", "pedigree_inbreeding": 0.0},
            "fresh": {"id": "fresh", "birth_generation": 1, "parents": [None, None], "birth_mode": "immigrant", "pedigree_inbreeding": 0.0},
        }

        matrix, assumed = reconstruct_kinship_matrix([seed, source, imported, fresh], records)

        self.assertAlmostEqual(seed.pedigree_inbreeding, 0.0)
        self.assertAlmostEqual(matrix["seed"]["seed"], 0.5)
        self.assertAlmostEqual(matrix["source"]["imported"], 0.5)
        self.assertAlmostEqual(imported.pedigree_inbreeding, 0.0)
        self.assertAlmostEqual(matrix["fresh"]["source"], 0.0)
        self.assertEqual(assumed, 0)

    def test_missing_shared_ancestry_is_counted_for_each_sibling_and_deep_pedigrees_are_iterative(self):
        rng = random.Random(775)
        siblings = [
            Individual(identifier, random_genome(rng, 0), birth_generation=1,
                       parents=("missing-parent", "missing-parent"), birth_mode="selfed")
            for identifier in ("sibling-a", "sibling-b")
        ]
        matrix, assumed = reconstruct_kinship_matrix(siblings, {})
        self.assertAlmostEqual(matrix["sibling-a"]["sibling-b"], 0.5)
        self.assertEqual(assumed, 2)

        records = {
            f"i{generation:05d}": {
                "id": f"i{generation:05d}",
                "birth_generation": generation,
                "parents": [None, None] if generation == 0 else [f"i{generation - 1:05d}"] * 2,
                "birth_mode": "founder" if generation == 0 else "selfed",
                "pedigree_inbreeding": 0.0,
            }
            for generation in range(1001)
        }
        deep = Individual(
            "i01000", random_genome(rng, 0), birth_generation=1000,
            parents=("i00999", "i00999"), birth_mode="selfed",
        )
        deep_matrix, deep_assumed = reconstruct_kinship_matrix([deep], records)
        self.assertGreater(deep_matrix[deep.id][deep.id], 0.99)
        self.assertEqual(deep_assumed, 1)

    def test_pruned_matrix_keeps_live_rows_for_later_births(self):
        rng = random.Random(776)
        source = Individual("source", random_genome(rng, 0))
        matrix = initialize_kinship_matrix([source])
        child = make_offspring("child", source, source, rng, 1, 0, 0.0)

        matrix = prune_kinship_matrix([child], matrix)
        self.assertEqual(set(matrix), {"child"})
        grandchild = make_offspring("grandchild", child, child, rng, 2, 0, 0.0)

        self.assertEqual(set(matrix), {"child", "grandchild"})
        self.assertAlmostEqual(grandchild.pedigree_inbreeding, 0.75)


if __name__ == "__main__":
    unittest.main()
