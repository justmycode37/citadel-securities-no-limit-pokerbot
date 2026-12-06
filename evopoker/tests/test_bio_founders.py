from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from evopoker.biology.genetics import STRATEGY_GENES, founder_genome, phenotype
from evopoker.founders import check_founders, load_founders, validate_founder_file


class FounderTests(unittest.TestCase):
    def test_valid_founder_loads_and_missing_author_files_are_fallbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {
                "author_model": "gemini-4-neon", "spec_version": 1,
                "founders": [{"name": "neon-a", "archetype": "tight", "rationale": "seed", "genes": {gene: 0.5 for gene in STRATEGY_GENES}, "life_history": {"lh_selfing": 0.1}}],
            }
            (root / "neon.json").write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(validate_founder_file(root / "neon.json"), [])
            genome = founder_genome(data["founders"][0]["genes"], random.Random(3), data["founders"][0]["life_history"], load_loci=5)
            values = phenotype(genome)
            self.assertEqual(len(genome["load"]), 5)
            self.assertEqual(set(values), set(STRATEGY_GENES) | {"lh_mutation_rate", "lh_recombination", "lh_choosiness", "lh_assortative", "lh_fecundity", "lh_selfing"} | {f"neutral_{c}" for c in "abcdefgh"})
            with self.assertWarns(RuntimeWarning):
                records, notices = load_founders(root)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["source_file"], "neon.json")
            self.assertTrue(any("sol.json" in note for note in notices))
            valid, messages = check_founders(root)
            self.assertTrue(valid)
            self.assertTrue(any("MISSING" in row for row in messages))

    def test_invalid_strategy_gene_range_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            data = {
                "author_model": "test", "spec_version": 1,
                "founders": [{"name": "bad", "archetype": "x", "rationale": "x", "genes": {gene: 0.5 for gene in STRATEGY_GENES}}],
            }
            data["founders"][0]["genes"][STRATEGY_GENES[0]] = 1.5
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertTrue(any("[0,1]" in error for error in validate_founder_file(path)))


if __name__ == "__main__":
    unittest.main()
