from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from evopoker.biology.events import _immigrant
from evopoker.biology.genetics import Individual, clone_individual, make_offspring, random_genome
from evopoker.biology.metrics import snapshot_metrics
from evopoker.report import build_report


class MetricReviewTests(unittest.TestCase):
    def test_pedigree_f_persists_when_parents_leave_and_clones_inherit_source_f(self):
        rng = random.Random(913)
        shared_parent_ids = ("grand-a", "grand-b")
        father = Individual("father", random_genome(rng, load_loci=0), birth_generation=0, parents=shared_parent_ids)
        mother = Individual("mother", random_genome(rng, load_loci=0), birth_generation=0, parents=shared_parent_ids)
        outcrossed = make_offspring("outcrossed", father, mother, rng, 1, 0, 0.0)
        father.pedigree_inbreeding = 0.25
        selfed = make_offspring("selfed", father, father, rng, 1, 0, 0.0)
        self.assertEqual(outcrossed.birth_mode, "sexual")
        self.assertEqual(selfed.birth_mode, "selfed")

        result = snapshot_metrics([[father, mother, outcrossed, selfed]], 1, [4], {})

        self.assertEqual(result["neutral_diversity_decay_ne"], result["metapopulation_effective_population_size"])
        self.assertIn("not a pedigree- or variance-based", result["neutral_diversity_decay_ne_note"])
        self.assertAlmostEqual(result["pedigree_inbreeding_estimate"], (0.25 + 0.625) / 2)
        self.assertEqual(result["pedigree_inbreeding_sample_count"], 2)
        self.assertEqual(result["pedigree_inbreeding_coverage"], 1.0)

        immigrant = Individual(
            "unrelated-immigrant", random_genome(rng, load_loci=0), birth_generation=1,
            birth_mode="immigrant", pedigree_inbreeding=0.0,
        )
        arrived = _immigrant(immigrant, lambda: "arrived", 2, 0, rng)
        self.assertEqual(arrived.birth_mode, "immigrant")
        clone = clone_individual(immigrant, "immigrant-clone", 2, 0)
        self.assertEqual(clone.birth_mode, "clone")
        self.assertEqual(clone.parents, (immigrant.id, immigrant.id))
        self.assertEqual(clone.pedigree_inbreeding, 0.0)
        clone_metrics = snapshot_metrics([[clone]], 2, [1], {})
        self.assertEqual(clone_metrics["pedigree_inbreeding_estimate"], 0.0)
        self.assertEqual(clone_metrics["pedigree_inbreeding_sample_count"], 1)

    def test_report_labels_diversity_decay_and_separates_migration_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "metrics.jsonl").write_text(json.dumps({
                "generation": 0,
                "population_by_deme": [4],
                "neutral_diversity_decay_ne": 12.5,
                "neutral_diversity_decay_ne_by_deme": [12.5],
                "pedigree_inbreeding_estimate": 0.1,
                "migration_proposal_count": 5,
                "migration_count": 3,
            }) + "\n", encoding="utf-8")

            report = build_report(run_dir)
            body = report.read_text(encoding="utf-8")

        self.assertIn("Neutral diversity decay estimate (not pedigree Ne)", body)
        self.assertIn("Pedigree inbreeding estimate from per-individual birth records", body)
        self.assertIn("Migration proposals and realized moves", body)
        self.assertIn("Migration counts represent realized transfers", body)


if __name__ == "__main__":
    unittest.main()
