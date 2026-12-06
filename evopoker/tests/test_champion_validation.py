import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evopoker.baselines import REFERENCE_GENES
from evopoker.poker_cli import (_champion_candidate_pool, _require_different_runs,
                                champion_main)


class ChampionValidationTests(unittest.TestCase):
    def test_candidate_pool_deduplicates_phenotypes_and_stratifies_code_eras(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "events.jsonl").write_text(json.dumps({
                "event": "code_upgrade", "generation": 53,
                "from_version": "old", "to_version": "new",
            }) + "\n", encoding="utf-8")
            rows = []
            for generation, score, marker in (
                (20, 100.0, 0.1), (45, 25.0, 0.2), (54, 1.0, 0.3),
                (80, 2.0, 0.4), (105, 3.0, 0.5), (130, 4.0, 0.6),
            ):
                phenotype = dict(REFERENCE_GENES, pf_open_early=marker)
                rows.append({"id": f"g{generation}", "generation": generation,
                             "hands": 1000, "shrunk_score": score,
                             "phenotype": phenotype})
            # Repeated fossil identity and strategy must not consume another
            # slot or preserve a stale score from an older generation.
            rows.append({"id": "g20", "generation": 131, "hands": 1000,
                         "shrunk_score": -1.0,
                         "phenotype": rows[0]["phenotype"]})

            pool = _champion_candidate_pool(rows, run, limit=6)

            self.assertEqual(len(pool), 6)
            self.assertEqual(len({entry["phenotype_hash"] for entry in pool}), 6)
            self.assertEqual(next(entry for entry in pool if entry["id"] == "g20")["generation"], 131)
            self.assertEqual({entry["era"] for entry in pool}, {"code:old", "code:new"})
            self.assertTrue(any(entry["pool_reason"] == "top within code era" for entry in pool))
            self.assertTrue(any(entry["pool_reason"] == "recent generation bin" for entry in pool))

    def test_invalid_or_incomplete_phenotypes_are_skipped_before_pooling(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            incomplete = dict(REFERENCE_GENES)
            incomplete.pop(next(iter(incomplete)))
            out_of_range = dict(REFERENCE_GENES, pf_open_early=1.1)
            rows = [
                {"id": "incomplete", "generation": 1, "hands": 1000,
                 "shrunk_score": 100.0, "phenotype": incomplete},
                {"id": "out-of-range", "generation": 2, "hands": 1000,
                 "shrunk_score": 50.0, "phenotype": out_of_range},
                {"id": "valid", "generation": 3, "hands": 1000,
                 "shrunk_score": 1.0, "phenotype": dict(REFERENCE_GENES)},
            ]

            pool = _champion_candidate_pool(rows, run, limit=1)

            self.assertEqual([entry["id"] for entry in pool], ["valid"])

    def test_standalone_export_does_not_inherit_parent_run_json_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "run.json").write_text(json.dumps({"seed": 101}), encoding="utf-8")
            (candidate / "fossils.jsonl").write_text(json.dumps({
                "id": "candidate", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")

            export_parent = root / "export-parent"
            export_parent.mkdir()
            (export_parent / "run.json").write_text(json.dumps({"seed": 101}), encoding="utf-8")
            exported = export_parent / "fossils.jsonl"
            exported.write_text(json.dumps({
                "id": "legacy", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(candidate, exported)

            exported.write_text(json.dumps({
                "id": "legacy", "run_seed": 202,
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            self.assertTrue(_require_different_runs(candidate, exported))

    def test_file_provenance_manifest_must_bind_the_export_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "run.json").write_text(json.dumps({"seed": 303}), encoding="utf-8")
            (candidate / "fossils.jsonl").write_text(json.dumps({
                "id": "candidate", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            manifest_parent = root / "manifest-parent"
            manifest_parent.mkdir()
            (manifest_parent / "run.json").write_text(json.dumps({"seed": 303}),
                                                        encoding="utf-8")
            exported = manifest_parent / "fossils.jsonl"
            exported.write_text(json.dumps({
                "id": "archive", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            manifest_path = Path(f"{exported}.provenance.json")
            manifest_path.write_text(json.dumps({"sha256": "0" * 64, "run_seed": 404}),
                                     encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(candidate, exported)

            manifest_path.write_text(json.dumps({
                "sha256": hashlib.sha256(exported.read_bytes()).hexdigest(),
                "run_seed": 404,
            }), encoding="utf-8")
            self.assertTrue(_require_different_runs(candidate, exported))

    def test_symlinked_export_follows_bound_manifest_next_to_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "run.json").write_text(json.dumps({"seed": 707}), encoding="utf-8")
            (candidate / "fossils.jsonl").write_text(json.dumps({
                "id": "candidate", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            export_dir = root / "exports"
            export_dir.mkdir()
            exported = export_dir / "legacy.jsonl"
            exported.write_text(json.dumps({
                "id": "legacy", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            Path(f"{exported}.provenance.json").write_text(json.dumps({
                "sha256": hashlib.sha256(exported.read_bytes()).hexdigest(),
                "run_seed": 808,
            }), encoding="utf-8")
            alias = root / "alias.jsonl"
            alias.symlink_to(exported)

            self.assertTrue(_require_different_runs(candidate, alias))

    def test_missing_fossil_id_is_consistent_in_champion_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "candidate"
            other = root / "other"
            output = root / "report"
            candidate.mkdir()
            other.mkdir()
            (candidate / "run.json").write_text(json.dumps({"seed": 909}), encoding="utf-8")
            (other / "run.json").write_text(json.dumps({"seed": 1001}), encoding="utf-8")
            (candidate / "fossils.jsonl").write_text(json.dumps({
                "generation": 10, "hands": 1000, "shrunk_score": 1.0,
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            (other / "fossils.jsonl").write_text(json.dumps({
                "id": "held-out", "generation": 10, "hands": 1000,
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")

            def fake_benchmark(candidate_spec, opponents, deals, domain, workers,
                               session_hands):
                return {"bb_per_100": 1.0, "ci95": 0.5, "deals": deals,
                        "sessions": 8, "by_opponent_group": {}, "seed_domain": domain}

            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(champion_main([
                    "--run", str(candidate), "--other-run", str(other), "--out", str(output),
                    "--pool-size", "1", "--shortlist", "1",
                    "--validation-deal-sets", "1", "--final-deal-sets", "1",
                    "--validation-session-hands", "1", "--final-session-hands", "1",
                    "--workers", "1",
                ]), 0)

            report = json.loads((output / "champion.json").read_text(encoding="utf-8"))
            expected_id = "fossil-0"
            self.assertEqual(report["pool"][0]["id"], expected_id)
            self.assertEqual(report["validation_table"][0]["id"], expected_id)
            self.assertEqual(report["final_table"][0]["id"], expected_id)
            markdown = (output / "champion.md").read_text(encoding="utf-8")
            self.assertIn(f"`{expected_id}`", markdown)

    def test_final_estimates_do_not_change_validation_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "candidate"
            other = root / "other"
            output = root / "report"
            candidate.mkdir()
            other.mkdir()
            (candidate / "run.json").write_text(json.dumps({"seed": 505}), encoding="utf-8")
            (other / "run.json").write_text(json.dumps({"seed": 606}), encoding="utf-8")
            rows = [
                {"id": "alpha", "generation": 10, "hands": 1000, "shrunk_score": 100.0,
                 "phenotype": dict(REFERENCE_GENES, pf_open_early=0.1)},
                {"id": "beta", "generation": 70, "hands": 1000, "shrunk_score": -1.0,
                 "phenotype": dict(REFERENCE_GENES, pf_open_early=0.9)},
            ]
            (candidate / "fossils.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            (other / "fossils.jsonl").write_text(json.dumps({
                "id": "held-out", "generation": 10, "hands": 1000,
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")

            def fake_benchmark(candidate_spec, opponents, deals, domain, workers,
                               session_hands):
                validation = domain == "shortlist-v1"
                if candidate_spec["id"].endswith("alpha"):
                    score = 8.0 if validation else -20.0
                else:
                    score = 2.0 if validation else 50.0
                return {"bb_per_100": score, "ci95": 1.0, "deals": deals,
                        "sessions": 8, "by_opponent_group": {}, "seed_domain": domain}

            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(champion_main([
                    "--run", str(candidate), "--other-run", str(other), "--out", str(output),
                    "--pool-size", "2", "--shortlist", "2",
                    "--validation-deal-sets", "2", "--final-deal-sets", "2",
                    "--validation-session-hands", "1", "--final-session-hands", "1",
                    "--workers", "1",
                ]), 0)

            report = json.loads((output / "champion.json").read_text(encoding="utf-8"))
            self.assertEqual(report["selected_id"], "alpha")
            self.assertEqual([row["id"] for row in report["validation_table"]], ["alpha", "beta"])
            self.assertEqual(report["final_table"][0]["benchmark"]["bb_per_100"], -20.0)
            self.assertEqual(report["final_table"][1]["benchmark"]["bb_per_100"], 50.0)
            self.assertTrue((output / "champion.md").is_file())
            self.assertNotEqual(output, candidate)


if __name__ == "__main__":
    unittest.main()
