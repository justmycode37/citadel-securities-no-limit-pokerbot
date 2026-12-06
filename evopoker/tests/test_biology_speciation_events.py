from __future__ import annotations

import json
import pickle
import random
import tempfile
import unittest
from pathlib import Path

from evopoker.biology.events import apply_events, prepare_environment
from evopoker.biology.genetics import Individual, random_genome
from evopoker.biology.speciation import detect_species, mating_success_probability
from evopoker.playground import evolve, resume_run
from evopoker.tests.test_bio_arena import fake_play_table


class ReproductiveIsolationTests(unittest.TestCase):
    @staticmethod
    def _genome(value: float):
        genome = random_genome(random.Random(110), load_loci=0)
        for homologs in genome["chromosomes"].values():
            for homolog in homologs:
                for allele in homolog["alleles"]:
                    allele["value"] = value
        return genome

    def test_complete_link_detection_does_not_chain_through_a_compatible_bridge(self):
        a = Individual("a", self._genome(0.0), deme=0)
        bridge = Individual("b", self._genome(0.18), deme=1)
        c = Individual("c", self._genome(0.36), deme=1)
        self.assertGreaterEqual(mating_success_probability(0.18, 10.0, 3), 0.9)
        self.assertLess(mating_success_probability(0.36, 10.0, 3), 0.9)

        result = detect_species(
            [a, bridge, c], hybrid_strength=10.0, min_mating_success=0.9,
            mating_attempts=3, return_diagnostics=True,
        )

        self.assertEqual(result["species_count"], 2)
        self.assertEqual(result["within_deme_pair_count"], 1)
        self.assertEqual(result["between_deme_pair_count"], 2)
        self.assertEqual(len(result["species_labels"]), 2)

    def test_placeholder_species_labels_are_never_inherited(self):
        genome = self._genome(0.5)
        population = [
            Individual("a", genome, species="founder"),
            Individual("b", self._genome(0.5), species="hybrid"),
            Individual("c", self._genome(0.5), species="invader"),
        ]
        allocated = iter(("sp00001234",))

        groups = detect_species(
            population, selection_enabled=True, min_mating_success=0.0,
            label_factory=lambda: next(allocated),
        )

        self.assertEqual(len(groups), 1)
        self.assertEqual({individual.species for individual in population}, {"sp00001234"})

    def test_generation_zero_births_include_current_clusters_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            founders = root / "founders"
            founders.mkdir()
            config = {
                "seed": 2490, "generations": 0,
                "population": {"demes": 1, "capacity": 6},
                "demes": [{"name": "one", "founder_authors": []}],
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
            checkpoint_path = run / "checkpoint.pkl"
            with checkpoint_path.open("rb") as stream:
                checkpoint = pickle.load(stream)
            checkpoint["species_labels"] = ["founder", "hybrid", "invader", "sp99999999"]
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream, protocol=pickle.HIGHEST_PROTOCOL)

            resume_run(run, generations=1, workers=1, play_table=fake_play_table)
            metrics = json.loads((run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
            event_rows = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]

        births = [row for row in event_rows if row.get("event") == "speciation" and row.get("generation") == 0]
        current_labels = set(metrics["reproductive_compatibility"]["species_labels"])
        self.assertEqual({row["parameters"]["species"] for row in births}, current_labels)
        self.assertTrue(all(row["parameters"]["population"] > 0 for row in births))


class EventDiagnosticsTests(unittest.TestCase):
    @staticmethod
    def _new_id_factory():
        counter = [0]

        def new_id():
            counter[0] += 1
            return f"event-{counter[0]}"

        return new_id

    def test_meteor_reports_only_demes_it_really_changes(self):
        rng = random.Random(111)
        demes = [
            [Individual(f"{deme}-{index}", random_genome(rng, 2), deme=deme) for index in range(5)]
            for deme in range(3)
        ]
        *_, logs = apply_events(
            demes, 0,
            {"meteor": {"probability": 1.0, "parameters": {"fraction": 0.0}}},
            {}, random.Random(1), self._new_id_factory(), base_capacities=[5] * 3,
        )
        log = logs[0]
        self.assertFalse(log["had_effect"])
        self.assertEqual(log["affected_demes"], [])
        self.assertEqual(log["deme_effects"], [])

        *_, logs = apply_events(
            demes, 1,
            {"meteor": {"probability": 1.0, "parameters": {"fraction": 0.4}}},
            {}, random.Random(2), self._new_id_factory(), base_capacities=[5] * 3,
        )
        log = logs[0]
        self.assertTrue(log["had_effect"])
        self.assertIsNone(log["deme"])
        self.assertEqual(log["affected_demes"], [0, 1, 2])
        self.assertEqual([row["deme"] for row in log["deme_effects"]], [0, 1, 2])

    def test_factor_one_resource_event_respects_an_active_famine_elsewhere(self):
        rng = random.Random(114)
        demes = [[Individual(f"{deme}-0", random_genome(rng, 0), deme=deme)] for deme in range(2)]
        runtime = {"capacity_changes": [{"until": 5, "factor": 0.5, "deme": 1}]}

        *_, capacities, _, _, logs = apply_events(
            demes, 3,
            {"resource_boom_famine": {"probability": 1.0, "parameters": {"factor": 1.0, "deme": 0}}},
            runtime, random.Random(3), lambda: "unused", base_capacities=[8, 8],
        )

        self.assertEqual(capacities, [8, 4])
        self.assertFalse(logs[0]["had_effect"])
        self.assertEqual(logs[0]["affected_demes"], [])

    def test_horizontal_transfer_is_logged_at_the_recipient_deme(self):
        rng = random.Random(112)
        left = random_genome(rng, 2)
        right = random_genome(rng, 2)
        for homologs in left["chromosomes"].values():
            for homolog in homologs:
                for allele in homolog["alleles"]:
                    allele["value"] = 0.0
        for homologs in right["chromosomes"].values():
            for homolog in homologs:
                for allele in homolog["alleles"]:
                    allele["value"] = 1.0
        demes = [
            [Individual("left", left, deme=0)],
            [Individual("right", right, deme=1)],
        ]
        *_, logs = apply_events(
            demes, 4,
            {"horizontal_gene_transfer": {"probability": 1.0, "parameters": {}}},
            {}, random.Random(9), self._new_id_factory(), base_capacities=[1, 1],
        )
        log = logs[0]
        self.assertTrue(log["had_effect"])
        self.assertEqual(log["deme"], log["parameters"]["recipient_deme"])
        self.assertEqual(log["affected_demes"], [log["parameters"]["recipient_deme"]])
        self.assertEqual(log["parameters"]["donor_deme"], 1 - log["deme"])

    def test_vicariance_blocks_all_crossing_edges_for_configured_subset(self):
        rng = random.Random(113)
        demes = [[Individual(f"{index}-0", random_genome(rng, 1), deme=index)] for index in range(4)]
        runtime = {}
        *_, blocked, logs = apply_events(
            demes, 2,
            {"continental_drift": {"probability": 1.0, "parameters": {
                "duration": 4, "isolated_demes": [0, 1],
            }}},
            runtime, random.Random(4), self._new_id_factory(), base_capacities=[1] * 4,
        )
        expected = {(0, 2), (2, 0), (0, 3), (3, 0), (1, 2), (2, 1), (1, 3), (3, 1)}
        self.assertTrue(expected.issubset(blocked))
        self.assertNotIn((0, 1), blocked)
        self.assertNotIn((2, 3), blocked)
        self.assertTrue(logs[0]["had_effect"])
        self.assertEqual(logs[0]["affected_demes"], [0, 1, 2, 3])
        self.assertEqual(len(logs[0]["parameters"]["edges"]), 4)

        *_, active_blocked = prepare_environment(runtime, {}, [1] * 4, 5)
        self.assertTrue(expected.issubset(active_blocked))
        *_, expired_blocked = prepare_environment(runtime, {}, [1] * 4, 6)
        self.assertFalse(expected & expired_blocked)


if __name__ == "__main__":
    unittest.main()
