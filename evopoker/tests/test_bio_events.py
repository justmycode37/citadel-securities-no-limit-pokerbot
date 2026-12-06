from __future__ import annotations

import random
import unittest

from evopoker.biology.events import EVENT_NAMES, _immigrant, apply_events
from evopoker.biology.genetics import Individual, random_genome


class EventTests(unittest.TestCase):
    def test_every_extreme_event_fires_and_logs_measured_effect(self):
        rng = random.Random(91)
        demes = [
            [Individual(f"{d}-{i}", random_genome(rng, load_loci=4), age=1, deme=d, energy=float(i)) for i in range(8)]
            for d in range(2)
        ]
        event_config = {
            "bottleneck": {"probability": 1.0, "parameters": {"survivors": 4}},
            "founder_effect": {"probability": 1.0, "parameters": {"target_deme": 0, "founders": 2}},
            "mass_extinction": {"probability": 1.0, "parameters": {"mode": "energy_quantile", "energy_quantile": 0.4, "kill_fraction": 0.5}},
            "meteor": {"probability": 1.0, "parameters": {"fraction": 0.0}},
            "epidemic": {"probability": 1.0, "parameters": {"kill_fraction": 0.0}},
            "climate_shift": {"probability": 1.0, "parameters": {"duration": 2, "climate": {"stack_bb": 40.0}}},
            "invasive_species": {"probability": 1.0, "parameters": {"target_deme": 1, "immigrants": 2}},
            "mutagen_burst": {"probability": 1.0, "parameters": {"duration": 2, "factor": 7.0}},
            "horizontal_gene_transfer": {"probability": 1.0, "parameters": {}},
            "resource_boom_famine": {"probability": 1.0, "parameters": {"duration": 2, "factor": 1.5}},
            "continental_drift": {"probability": 1.0, "parameters": {"duration": 2, "edge": [0, 1]}},
        }
        counter = [0]
        def new_id():
            counter[0] += 1
            return f"event-{counter[0]}"
        runtime, climate, capacities, mutagen, blocked, logs = apply_events(
            demes, 4, event_config, {}, rng, new_id,
            base_climate={"stack_bb": 100.0, "ante_bb": 0.0, "table_size": 6},
            base_capacities=[8, 8],
        )
        self.assertEqual({row["event"] for row in logs}, set(EVENT_NAMES))
        self.assertTrue(all("heterozygosity_before" in row["effect"] and "heterozygosity_after" in row["effect"] for row in logs))
        self.assertEqual(climate["stack_bb"], 40.0)
        self.assertEqual(mutagen, 7.0)
        self.assertEqual(capacities, [12, 12])
        self.assertIn((0, 1), blocked)
        self.assertGreaterEqual(sum(map(len, demes)), 2)

    def test_mass_extinction_breaks_equal_energy_ties_and_bounds_mortality(self):
        rng = random.Random(92)
        deme = [Individual(f"tie-{i}", random_genome(rng, load_loci=0), age=1, energy=0.0) for i in range(48)]
        demes = [deme]
        *_, logs = apply_events(
            demes, 0,
            {"mass_extinction": {"probability": 1.0, "parameters": {"energy_quantile": 0.25, "kill_fraction": 1.0}}},
            {}, rng, lambda: "unused", base_capacities=[48],
        )
        self.assertGreaterEqual(len(demes[0]), 24)
        self.assertEqual(logs[0]["parameters"]["eligible_count"], 12)
        self.assertEqual(logs[0]["parameters"]["killed"], 12)

    def test_epidemic_clusters_by_genotype_and_kills_singleton_cluster(self):
        rng = random.Random(93)
        deme = [Individual(f"epi-{i}", random_genome(rng, load_loci=0), age=1) for i in range(8)]
        demes = [deme]
        *_, logs = apply_events(
            demes, 0,
            {"epidemic": {"probability": 1.0, "parameters": {"kill_fraction": 1.0, "genotype_distance": 0.0}}},
            {}, rng, lambda: "unused", base_capacities=[8],
        )
        self.assertGreater(logs[0]["parameters"]["killed"], 0)
        self.assertEqual(len(demes[0]), 7)

    def test_epidemic_targets_a_populated_deme_and_stochastically_rounds_small_cap(self):
        rng = random.Random(950)
        genome = random_genome(rng, load_loci=0)
        outcomes = []
        for seed in range(30):
            target = [
                Individual(f"small-{seed}-{index}", genome, age=1, deme=1)
                for index in range(2)
            ]
            demes = [[], target]
            *_, logs = apply_events(
                demes, 0,
                {"epidemic": {"probability": 1.0, "parameters": {
                    "genotype_distance": 0.0, "kill_fraction": 1.0,
                    "max_mortality_fraction": 0.35,
                }}},
                {}, random.Random(seed), lambda: "unused", base_capacities=[0, 2],
            )
            self.assertEqual(logs[0]["deme"], 1)
            self.assertLessEqual(logs[0]["parameters"]["killed"], 1)
            outcomes.append(logs[0]["parameters"]["killed"])
        self.assertIn(1, outcomes)
        self.assertIn(0, outcomes)

    def test_random_fallback_immigrant_is_cloned_unless_fresh_founder_requested(self):
        rng = random.Random(94)
        genome = random_genome(rng, load_loci=3)
        for homologs in genome["chromosomes"].values():
            for homolog in homologs:
                for allele in homolog["alleles"]:
                    allele["value"] = 0.0
        source = Individual("fallback", genome, age=1, founder="random-fallback:neon")
        clone = _immigrant(source, lambda: "clone", 4, 1, rng)
        fresh = _immigrant(source, lambda: "fresh", 4, 1, rng, fresh_founder=True)
        self.assertEqual(clone.genome, source.genome)
        self.assertEqual(clone.parents, ("fallback", "fallback"))
        self.assertNotEqual(fresh.genome, source.genome)
        self.assertEqual(fresh.parents, (None, None))

    def test_resource_event_draws_both_boom_and_famine(self):
        outcomes = set()
        for seed in range(20):
            rng = random.Random(seed)
            deme = [Individual("resource", random_genome(rng, load_loci=0), age=1)]
            *_, logs = apply_events(
                [deme], 0,
                {"resource_boom_famine": {"probability": 1.0, "parameters": {"boom_factor": 1.5, "famine_factor": 0.5}}},
                {}, rng, lambda: "unused", base_capacities=[8],
            )
            outcomes.add(logs[0]["parameters"]["outcome"])
        self.assertEqual(outcomes, {"boom", "famine"})


if __name__ == "__main__":
    unittest.main()
