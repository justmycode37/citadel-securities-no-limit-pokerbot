from __future__ import annotations

import random
import unittest

from evopoker.biology.events import apply_events
from evopoker.biology.genetics import Individual, random_genome


class EventCapacityDefaultTests(unittest.TestCase):
    def test_overlapping_capacity_events_share_one_default_base(self):
        deme = [Individual("organism", random_genome(random.Random(880), load_loci=0))]

        _, _, capacities, _, _, events = apply_events(
            [deme], 2,
            {"resource_boom_famine": {
                "probability": 1.0,
                "parameters": {"factor": 2.0, "duration": 3, "deme": 0},
            }},
            {"capacity_changes": [{"until": 5, "factor": 0.5, "deme": 0}]},
            random.Random(881), lambda: "unused",
        )

        self.assertEqual(capacities, [48])
        self.assertTrue(events[0]["had_effect"])
        self.assertEqual(events[0]["effect"]["population_after"], 1)


if __name__ == "__main__":
    unittest.main()
