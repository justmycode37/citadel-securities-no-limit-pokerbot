import unittest

from evopoker.benchmark import run_benchmark
from evopoker.baselines import REFERENCE_GENES


class BenchmarkSessionLengthTests(unittest.TestCase):
    def test_custom_session_length_controls_independent_ci_units(self):
        candidate = {"kind": "genome", "id": "candidate",
                     "phenotype": dict(REFERENCE_GENES)}
        opponents = [{"kind": "baseline", "id": "tag", "name": "tag"}]
        result = run_benchmark(candidate, opponents, 3, "short-sessions", workers=1,
                               session_hands=1)
        self.assertEqual(result["session_hands"], 1)
        self.assertEqual(result["sessions"], 3)
        self.assertEqual(result["deals"], 3)
        self.assertIsNone(result["ci95"])


if __name__ == "__main__":
    unittest.main()
