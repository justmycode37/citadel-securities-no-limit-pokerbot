from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from evopoker.biology.events import _immigrant
from evopoker.biology.genetics import Individual, random_genome
from evopoker.playground import _build_founder_pool, _upgrade_individual_schema


class FounderProvenanceTests(unittest.TestCase):
    def test_random_fallback_pool_is_a_template_but_seeded_draws_are_fresh(self):
        from evopoker.playground import _seed_population

        with tempfile.TemporaryDirectory() as tmp:
            config = {
                "founders": {"directory": tmp},
                "demes": [{"founder_authors": ["neon"]}],
                "population": {"demes": 1, "capacity": 3},
                "biology": {"load_loci": 0}, "ecology": {},
            }
            pool, _ = _build_founder_pool(config, random.Random(41), load_loci=0)
            template = pool[0]

            self.assertEqual(template.founder_genome_origin, "template")
            self.assertEqual(template.founder_template_id, template.id)
            self.assertAlmostEqual(template.founder_template_self_kinship, 0.5)

            population, _, _, _, _ = _seed_population(config, random.Random(42))
            self.assertTrue(all(item.founder_genome_origin == "fresh_random_draw" for item in population[0]))
            self.assertTrue(all(item.genome != template.genome for item in population[0]))

    def test_legacy_fallback_clones_are_recovered_as_template_copies(self):
        rng = random.Random(52)
        template = Individual(
            "founder-random-neon", random_genome(rng, load_loci=0), age=1,
            founder="random-fallback:neon", founder_genome_origin="fresh_random_draw",
        )
        copied = Individual(
            "copy", template.genome, age=0, birth_generation=4, parents=(template.id, template.id),
            founder="random-fallback:neon", birth_mode="immigrant",
            founder_genome_origin="fresh_random_draw",
        )
        fresh = Individual(
            "fresh", random_genome(rng, load_loci=0), age=1, birth_generation=0,
            parents=(template.id, template.id), founder="random-fallback:neon",
            birth_mode="founder", founder_genome_origin="fresh_random_draw",
        )
        checkpoint = {"population": [[copied, fresh]], "founder_pool": [template]}

        with tempfile.TemporaryDirectory() as tmp:
            _upgrade_individual_schema(checkpoint, Path(tmp))

        self.assertEqual(template.founder_genome_origin, "template")
        self.assertEqual(copied.founder_genome_origin, "template_copy")
        self.assertEqual(copied.founder_template_id, template.id)
        self.assertEqual(fresh.founder_genome_origin, "fresh_random_draw")

    def test_fresh_event_immigrant_records_random_draw_origin(self):
        rng = random.Random(63)
        source = Individual("source", random_genome(rng, load_loci=0), founder="template")
        immigrant = _immigrant(source, lambda: "immigrant", 3, 0, rng, fresh_founder=True)

        self.assertEqual(immigrant.founder_genome_origin, "fresh_random_draw")
        self.assertEqual(immigrant.parents, (None, None))


if __name__ == "__main__":
    unittest.main()
