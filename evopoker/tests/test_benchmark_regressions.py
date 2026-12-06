import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evopoker.baselines import BASELINE_NAMES, REFERENCE_GENES
from evopoker.benchmark import (BENCHMARK_TABLE_SIZE, CHAMPION_DEFAULT_DEAL_SETS,
                                CHAMPION_FINAL_DEFAULT_DEAL_SETS,
                                CHAMPION_FINAL_SESSION_HANDS,
                                CHAMPION_VALIDATION_SESSION_HANDS,
                                MIN_CI_SESSIONS, _run_session, _summary)
from evopoker.poker_cli import (MAX_HELD_OUT_FOSSILS, _load_fossils,
                                DEFAULT_CHAMPION_POOL_SIZE, DEFAULT_CHAMPION_SHORTLIST,
                                _load_founders,
                                _require_different_runs, _stratified_fossil_panel,
                                bench_main, champion_main)


class BenchmarkRegressionTests(unittest.TestCase):
    def test_duplicate_lanes_rotate_button_synchronously(self):
        candidate = {"kind": "baseline", "id": "tag", "name": "tag"}
        opponent = {"kind": "baseline", "id": "station", "name": "calling-station"}
        calls = []

        def fake_play_hand(policies, ids, stack_bb, button, seed):
            calls.append((seed, button))
            fields = ("hands", "vpip_hands", "pfr_hands", "bets", "raises", "calls",
                      "folds_to_bet", "faced_bet", "saw_flop", "showdowns",
                      "showdown_wins", "bb_won_showdown")
            stats = [{key: 0 for key in fields} for _ in policies]
            return [0.0] * len(policies), stats

        with patch("evopoker.benchmark.play_hand", side_effect=fake_play_hand):
            _run_session((candidate, [("station", opponent)], 2, 3, "rotation-test", 100.0))

        self.assertEqual(len(calls), 3 * BENCHMARK_TABLE_SIZE)
        self.assertEqual([button for _seed, button in calls],
                         [2] * 6 + [3] * 6 + [4] * 6)
        for deal in range(3):
            self.assertEqual(len({seed for seed, _button in calls[deal * 6:(deal + 1) * 6]}), 1)

    def test_tail_session_weights_bb100_but_ci_uses_session_count(self):
        tail = _summary([(1.0, 50), (0.0, 1)], 51)
        self.assertAlmostEqual(tail["bb_per_100"], 100.0 * 50 / 51)
        self.assertEqual(tail["win_rate"], 0.5)
        self.assertEqual(tail["sessions"], 2)
        self.assertIsNone(tail["ci95"])

        samples = [(0.0, 50)] * (MIN_CI_SESSIONS - 1) + [(1.0, 1)]
        total_deals = sum(weight for _value, weight in samples)
        many_sessions = _summary(samples, total_deals)
        self.assertEqual(many_sessions["sessions"], MIN_CI_SESSIONS)
        self.assertAlmostEqual(many_sessions["bb_per_100"], 100.0 / total_deals)
        mean = 1.0 / total_deals
        residuals = sum((weight * (value - mean)) ** 2 for value, weight in samples)
        expected_ci = 1.96 * 100.0 * (MIN_CI_SESSIONS / (MIN_CI_SESSIONS - 1)
                                       * residuals / total_deals**2) ** 0.5
        self.assertAlmostEqual(many_sessions["ci95"], expected_ci)

    def test_held_out_fossils_are_bounded_deterministic_and_generation_stratified(self):
        records = [{"generation": generation, "id": f"g{generation}-f{fossil}",
                    "phenotype": dict(REFERENCE_GENES)}
                   for generation in range(30) for fossil in range(3)]
        panel = _stratified_fossil_panel(records)
        self.assertEqual(len(panel), MAX_HELD_OUT_FOSSILS)
        self.assertEqual([row["id"] for row in panel],
                         [row["id"] for row in _stratified_fossil_panel(records)])
        generations = [row["generation"] for row in panel]
        self.assertEqual(generations, sorted(generations))
        self.assertEqual(generations[0], 1)
        self.assertGreaterEqual(len(set(generations)), 10)
        self.assertEqual(_stratified_fossil_panel(records[:5]), records[:5])

        recurring = [{"generation": generation, "id": f"early-{generation}",
                      "phenotype": dict(REFERENCE_GENES)} for generation in range(11)]
        recurring += [{"generation": generation, "id": "late-champion",
                       "phenotype": dict(REFERENCE_GENES)} for generation in range(11, 100)]
        recurring_panel = _stratified_fossil_panel(recurring)
        self.assertEqual(len(recurring_panel), MAX_HELD_OUT_FOSSILS)
        self.assertEqual(max(row["generation"] for row in recurring_panel), 99)
        self.assertEqual(len({row["id"] for row in recurring_panel}), MAX_HELD_OUT_FOSSILS)

        with tempfile.TemporaryDirectory() as temporary:
            fossil_file = Path(temporary) / "fossils.jsonl"
            fossil_file.write_text("\n".join(json.dumps(row) for row in records) + "\n",
                                   encoding="utf-8")
            loaded_unbounded = _load_fossils(fossil_file)
            loaded_panel = _load_fossils(fossil_file, limit=MAX_HELD_OUT_FOSSILS)
        self.assertEqual(len(loaded_unbounded), len(records))
        self.assertEqual(len(loaded_panel), MAX_HELD_OUT_FOSSILS)

    def test_bench_bounds_fossil_panels_for_other_run_and_fossils_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate"
            other_run = root / "other"
            supplied_run = root / "supplied"
            founders = root / "no-founders"
            for directory in (candidate_run, other_run, supplied_run, founders):
                directory.mkdir()
            (candidate_run / "run.json").write_text(json.dumps({"seed": 10}), encoding="utf-8")
            (other_run / "run.json").write_text(json.dumps({"seed": 20}), encoding="utf-8")
            (supplied_run / "run.json").write_text(json.dumps({"seed": 30}), encoding="utf-8")
            candidate = {"id": "candidate", "phenotype": dict(REFERENCE_GENES)}
            records = [{"id": f"held-{generation}", "generation": generation,
                        "phenotype": dict(REFERENCE_GENES)} for generation in range(30)]
            (candidate_run / "fossils.jsonl").write_text(
                json.dumps(candidate) + "\n", encoding="utf-8")
            for directory in (other_run, supplied_run):
                supplied_records = ([{**row, "run_seed": 30} for row in records]
                                    if directory == supplied_run else records)
                (directory / "fossils.jsonl").write_text(
                    "\n".join(json.dumps(row) for row in supplied_records) + "\n", encoding="utf-8")

            seen_ids = []

            def fake_benchmark(_candidate, opponents, _deals, _domain, _workers):
                seen_ids.append([opponent["id"] for opponent in opponents
                                 if opponent["id"].startswith("fossil:")])
                return {"ok": True}

            for source_option, source in (("--other-run", other_run),
                                          ("--fossils", supplied_run / "fossils.jsonl")):
                with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                        redirect_stdout(io.StringIO()):
                    result = bench_main([
                        "--run", str(candidate_run), source_option, str(source),
                        "--opponents", "none", "--founders-dir", str(founders),
                        "--deal-sets", "1",
                    ])
                self.assertEqual(result, 0)

            self.assertEqual(len(seen_ids), 2)
            self.assertEqual([len(ids) for ids in seen_ids], [MAX_HELD_OUT_FOSSILS] * 2)
            self.assertEqual(seen_ids[0], seen_ids[1])

    def test_bench_fossils_rejects_same_archive_and_same_seed_as_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate"
            same_seed_run = root / "same-seed"
            candidate_run.mkdir()
            same_seed_run.mkdir()
            (candidate_run / "run.json").write_text(
                json.dumps({"config": {"seed": 41}}), encoding="utf-8")
            (same_seed_run / "run.json").write_text(
                json.dumps({"seed": 41}), encoding="utf-8")
            linked_same_seed = root / "linked-same-seed"
            linked_same_seed.symlink_to(same_seed_run, target_is_directory=True)
            for directory in (candidate_run, same_seed_run):
                row = {"id": directory.name, "phenotype": dict(REFERENCE_GENES)}
                if directory == same_seed_run:
                    row["run_seed"] = 41
                (directory / "fossils.jsonl").write_text(
                    json.dumps(row) + "\n",
                    encoding="utf-8")

            hard_link_run = root / "hard-link-run"
            hard_link_run.mkdir()
            (hard_link_run / "run.json").write_text(
                json.dumps({"seed": 99}), encoding="utf-8")
            (hard_link_run / "fossils.jsonl").hardlink_to(candidate_run / "fossils.jsonl")
            with self.assertRaisesRegex(ValueError, "different run"):
                _require_different_runs(candidate_run, hard_link_run)

            for source, message in (
                    (candidate_run / "fossils.jsonl", "--fossils must identify a different run"),
                    (same_seed_run / "fossils.jsonl", "--fossils must have a different run seed"),
                    (linked_same_seed, "--fossils must have a different run seed")):
                error = io.StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit):
                    bench_main(["--run", str(candidate_run), "--fossils", str(source),
                                "--opponents", "none"])
                self.assertIn(message, error.getvalue())

            positional_run = root / "positional"
            positional_seed_run = root / "positional-same-seed"
            positional_run.mkdir()
            positional_seed_run.mkdir()
            (positional_run / "run.json").write_text(
                json.dumps({"seed": 51}), encoding="utf-8")
            (positional_seed_run / "run.json").write_text(
                json.dumps({"config": {"seed": 51}}), encoding="utf-8")
            candidate_file = positional_run / "candidate.json"
            candidate_file.write_text(json.dumps({
                "id": "candidate", "phenotype": dict(REFERENCE_GENES)}), encoding="utf-8")
            (positional_seed_run / "fossils.jsonl").write_text(
                json.dumps({"id": "held-out", "phenotype": dict(REFERENCE_GENES)}) + "\n",
                encoding="utf-8")
            positional_cases = (
                (candidate_file, "--fossils must identify a different run"),
                # A standalone candidate export cannot inherit the sibling
                # run.json identity, so this comparison is unverified.
                (positional_seed_run, "held-out provenance is unknown"),
            )
            for source, message in positional_cases:
                error = io.StringIO()
                with redirect_stderr(error), self.assertRaises(SystemExit):
                    bench_main([str(candidate_file), "--fossils", str(source),
                                "--opponents", "none"])
                self.assertIn(message, error.getvalue())

    def test_bench_requires_or_labels_positive_held_out_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate"
            archive_copy = root / "archive-copy"
            founders = root / "empty-founders"
            for directory in (candidate_run, archive_copy, founders):
                directory.mkdir()
            fossil = {"id": "fossil", "phenotype": dict(REFERENCE_GENES)}
            (candidate_run / "fossils.jsonl").write_text(
                json.dumps(fossil) + "\n", encoding="utf-8")
            (archive_copy / "fossils.jsonl").write_text(
                json.dumps(fossil) + "\n", encoding="utf-8")

            error = io.StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit):
                bench_main([
                    "--run", str(candidate_run), "--other-run", str(archive_copy),
                    "--opponents", "none", "--founders-dir", str(founders),
                    "--deal-sets", "1",
                ])
            self.assertIn("held-out provenance is unknown", error.getvalue())
            self.assertIn("--allow-unverified-heldout", error.getvalue())

            seen_groups = []

            def fake_benchmark(_candidate, opponents, _deals, _domain, _workers):
                seen_groups.extend(opponent["benchmark_group"] for opponent in opponents)
                return {"bb_per_100": 0.0, "ci95": None}

            output = io.StringIO()
            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(output):
                result = bench_main([
                    "--run", str(candidate_run), "--other-run", str(archive_copy),
                    "--allow-unverified-heldout", "--opponents", "none",
                    "--founders-dir", str(founders), "--deal-sets", "1",
                ])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(output.getvalue())["held_out_provenance"], "unverified")
            self.assertTrue(all(group.startswith("unverified held-out") for group in seen_groups))

            baseline_error = io.StringIO()
            with redirect_stderr(baseline_error), self.assertRaises(SystemExit):
                bench_main([
                    "calling-station", "--fossils", str(archive_copy / "fossils.jsonl"),
                    "--opponents", "none", "--founders-dir", str(founders),
                    "--deal-sets", "1",
                ])
            self.assertIn("held-out provenance is unknown", baseline_error.getvalue())
            baseline_output = io.StringIO()
            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(baseline_output):
                result = bench_main([
                    "calling-station", "--fossils", str(archive_copy / "fossils.jsonl"),
                    "--allow-unverified-heldout", "--opponents", "none",
                    "--founders-dir", str(founders), "--deal-sets", "1",
                ])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(baseline_output.getvalue())["held_out_provenance"],
                             "unverified")

            mixed_schema = root / "mixed-schema.jsonl"
            mixed_schema.write_text("\n".join(json.dumps(row) for row in (
                {"run_seed": 8, "phenotype": dict(REFERENCE_GENES)},
                {"run_id": "run-b", "phenotype": dict(REFERENCE_GENES)},
            )) + "\n", encoding="utf-8")
            mixed_schema_error = io.StringIO()
            with redirect_stderr(mixed_schema_error), self.assertRaises(SystemExit):
                bench_main([
                    "calling-station", "--fossils", str(mixed_schema),
                    "--opponents", "none", "--founders-dir", str(founders),
                    "--deal-sets", "1",
                ])
            self.assertIn("held-out provenance is unknown", mixed_schema_error.getvalue())
            mixed_schema_output = io.StringIO()
            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(mixed_schema_output):
                result = bench_main([
                    "calling-station", "--fossils", str(mixed_schema),
                    "--allow-unverified-heldout", "--opponents", "none",
                    "--founders-dir", str(founders), "--deal-sets", "1",
                ])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(mixed_schema_output.getvalue())["held_out_provenance"],
                             "unverified")

            known_archive = root / "known-archive"
            known_archive.mkdir()
            (known_archive / "run.json").write_text(json.dumps({"seed": 42}),
                                                     encoding="utf-8")
            (known_archive / "fossils.jsonl").write_text(
                json.dumps(fossil) + "\n", encoding="utf-8")
            known_output = io.StringIO()
            original_cwd = Path.cwd()
            (root / "run.json").write_text(json.dumps({"seed": 42}), encoding="utf-8")
            try:
                os.chdir(root)
                with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                        redirect_stdout(known_output):
                    result = bench_main([
                        "calling-station", "--other-run", str(known_archive),
                        "--opponents", "none", "--founders-dir", str(founders),
                        "--deal-sets", "1",
                    ])
            finally:
                os.chdir(original_cwd)
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(known_output.getvalue())["held_out_provenance"],
                             "verified")

    def test_fossil_row_run_seed_and_run_id_verify_provenance_without_run_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "candidate.jsonl"
            other = root / "other.jsonl"
            candidate.write_text(json.dumps({"run_seed": 10, "run_id": "run-a",
                                             "phenotype": dict(REFERENCE_GENES)}) + "\n",
                                 encoding="utf-8")
            other.write_text(json.dumps({"run_seed": 20, "run_id": "run-b",
                                         "phenotype": dict(REFERENCE_GENES)}) + "\n",
                              encoding="utf-8")
            self.assertTrue(_require_different_runs(candidate, other, "--fossils"))

            same_id = root / "same-id.jsonl"
            same_id.write_text(json.dumps({"run_id": "run-a",
                                           "phenotype": dict(REFERENCE_GENES)}) + "\n",
                               encoding="utf-8")
            no_seed_candidate = root / "no-seed-candidate.jsonl"
            no_seed_candidate.write_text(json.dumps({"run_id": "run-a",
                                                     "phenotype": dict(REFERENCE_GENES)}) + "\n",
                                         encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different run id"):
                _require_different_runs(no_seed_candidate, same_id, "--fossils")
            different_id = root / "different-id.jsonl"
            different_id.write_text(json.dumps({"run_id": "run-b",
                                                "phenotype": dict(REFERENCE_GENES)}) + "\n",
                                    encoding="utf-8")
            self.assertTrue(_require_different_runs(no_seed_candidate, different_id,
                                                    "--fossils"))

            candidate_same_seed = root / "candidate-same-seed.jsonl"
            other_same_seed = root / "other-same-seed.jsonl"
            candidate_same_seed.write_text(json.dumps({
                "run_seed": 10, "run_id": "run-a", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            other_same_seed.write_text(json.dumps({
                "run_seed": 10, "run_id": "run-b", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different run seed"):
                _require_different_runs(candidate_same_seed, other_same_seed, "--fossils")

            same_id_different_seed = root / "same-id-different-seed.jsonl"
            same_id_different_seed.write_text(json.dumps({
                "run_seed": 20, "run_id": "run-a", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different run id"):
                _require_different_runs(candidate_same_seed, same_id_different_seed, "--fossils")

            mixed_archive = root / "mixed-archive.jsonl"
            mixed_archive.write_text("\n".join(json.dumps(row) for row in (
                {"run_seed": 20, "run_id": "run-a", "phenotype": dict(REFERENCE_GENES)},
                {"run_seed": 20, "run_id": "run-b", "phenotype": dict(REFERENCE_GENES)},
            )) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicting provenance"):
                _require_different_runs(candidate_same_seed, mixed_archive, "--fossils",
                                        allow_unverified=True)

            partial_archive = root / "partial-archive.jsonl"
            partial_archive.write_text("\n".join(json.dumps(row) for row in (
                {"run_seed": 20, "phenotype": dict(REFERENCE_GENES)},
                {"phenotype": dict(REFERENCE_GENES)},
            )) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(candidate_same_seed, partial_archive, "--fossils")
            self.assertFalse(_require_different_runs(
                candidate_same_seed, partial_archive, "--fossils", allow_unverified=True))

            metadata_run = root / "metadata-run"
            metadata_run.mkdir()
            (metadata_run / "run.json").write_text(json.dumps({"seed": 7}),
                                                   encoding="utf-8")
            (metadata_run / "fossils.jsonl").write_text(json.dumps({
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            alternate_spelling = root / "alternate-seed.jsonl"
            alternate_spelling.write_text(json.dumps({
                "run_seed": 7.0, "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different run seed"):
                _require_different_runs(metadata_run, alternate_spelling, "--fossils")

            blank_seed = root / "blank-seed.jsonl"
            blank_seed.write_text(json.dumps({
                "run_seed": "  ", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(metadata_run, blank_seed, "--fossils")

            malformed_sidecar_rows = root / "malformed-sidecar-rows"
            malformed_sidecar_rows.mkdir()
            (malformed_sidecar_rows / "run.json").write_text("{broken", encoding="utf-8")
            (malformed_sidecar_rows / "fossils.jsonl").write_text(json.dumps({
                "run_seed": 8, "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            self.assertTrue(_require_different_runs(
                metadata_run, malformed_sidecar_rows, "--fossils"))

            deeply_nested_sidecar = root / "deeply-nested-sidecar"
            deeply_nested_sidecar.mkdir()
            nested_json = ('{"seed": 8, "config":' + "[" * 20000 + "0"
                           + "]" * 20000 + "}")
            (deeply_nested_sidecar / "run.json").write_text(nested_json, encoding="utf-8")
            (deeply_nested_sidecar / "fossils.jsonl").write_text(json.dumps({
                "run_seed": 8, "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            self.assertTrue(_require_different_runs(
                metadata_run, deeply_nested_sidecar, "--fossils"))

            malformed_sidecar_unknown = root / "malformed-sidecar-unknown"
            malformed_sidecar_unknown.mkdir()
            (malformed_sidecar_unknown / "run.json").write_text("{broken", encoding="utf-8")
            (malformed_sidecar_unknown / "fossils.jsonl").write_text(json.dumps({
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(metadata_run, malformed_sidecar_unknown, "--fossils")
            self.assertFalse(_require_different_runs(
                metadata_run, malformed_sidecar_unknown, "--fossils",
                allow_unverified=True))

            unresolved_config_rows = root / "unresolved-config-rows"
            unresolved_config_rows.mkdir()
            (unresolved_config_rows / "run.json").write_text(json.dumps({
                "config": "~evopoker_user_that_does_not_exist/config.json",
            }), encoding="utf-8")
            (unresolved_config_rows / "fossils.jsonl").write_text(json.dumps({
                "run_seed": 8, "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            self.assertTrue(_require_different_runs(
                metadata_run, unresolved_config_rows, "--fossils"))

            unresolved_config_unknown = root / "unresolved-config-unknown"
            unresolved_config_unknown.mkdir()
            (unresolved_config_unknown / "run.json").write_text(json.dumps({
                "config": "~evopoker_user_that_does_not_exist/config.json",
            }), encoding="utf-8")
            (unresolved_config_unknown / "fossils.jsonl").write_text(json.dumps({
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            self.assertFalse(_require_different_runs(
                metadata_run, unresolved_config_unknown, "--fossils",
                allow_unverified=True))

            partial_comparable = root / "partial-comparable.jsonl"
            partial_comparable.write_text("\n".join(json.dumps(row) for row in (
                {"run_seed": 8, "phenotype": dict(REFERENCE_GENES)},
                {"run_id": "run-b", "phenotype": dict(REFERENCE_GENES)},
            )) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(metadata_run, partial_comparable, "--fossils")
            self.assertFalse(_require_different_runs(
                metadata_run, partial_comparable, "--fossils", allow_unverified=True))

            run_id_candidate = root / "run-id-candidate.jsonl"
            run_id_candidate.write_text(json.dumps({
                "run_id": "run-a", "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            non_comparable_metadata = root / "non-comparable-metadata"
            non_comparable_metadata.mkdir()
            (non_comparable_metadata / "run.json").write_text(
                json.dumps({"seed": 8}), encoding="utf-8")
            (non_comparable_metadata / "fossils.jsonl").write_text("\n".join(
                json.dumps(row) for row in (
                    {"run_id": "run-b", "phenotype": dict(REFERENCE_GENES)},
                    {"phenotype": dict(REFERENCE_GENES)},
                )) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(run_id_candidate, non_comparable_metadata, "--fossils")
            self.assertFalse(_require_different_runs(
                run_id_candidate, non_comparable_metadata, "--fossils",
                allow_unverified=True))

            conflicted = root / "conflicted.jsonl"
            conflicted.write_text("\n".join(json.dumps(row) for row in (
                {"run_seed": 8, "phenotype": dict(REFERENCE_GENES)},
                {"run_seed": 9, "phenotype": dict(REFERENCE_GENES)},
            )) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicting provenance"):
                _require_different_runs(metadata_run, conflicted, "--fossils",
                                        allow_unverified=True)

            conflicting_metadata = root / "conflicting-metadata"
            conflicting_metadata.mkdir()
            (conflicting_metadata / "run.json").write_text(
                json.dumps({"seed": 7, "run_seed": 8}), encoding="utf-8")
            (conflicting_metadata / "fossils.jsonl").write_text(json.dumps({
                "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicting provenance"):
                _require_different_runs(metadata_run, conflicting_metadata, "--fossils",
                                        allow_unverified=True)

            malformed_id = root / "malformed-run-id.jsonl"
            malformed_id.write_text(json.dumps({
                "run_id": [], "phenotype": dict(REFERENCE_GENES),
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance is unknown"):
                _require_different_runs(no_seed_candidate, malformed_id, "--fossils")

    def test_champion_can_run_with_unknown_held_out_provenance_only_when_labeled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate"
            other_run = root / "archive-copy"
            founders = root / "empty-founders"
            for directory in (candidate_run, other_run, founders):
                directory.mkdir()
            candidate = {"id": "candidate-1", "generation": 1, "hands": 1000,
                         "shrunk_score": 2.0, "phenotype": dict(REFERENCE_GENES)}
            held_out = {"id": "held-out", "phenotype": dict(REFERENCE_GENES)}
            (candidate_run / "fossils.jsonl").write_text(json.dumps(candidate) + "\n",
                                                         encoding="utf-8")
            (other_run / "fossils.jsonl").write_text(json.dumps(held_out) + "\n",
                                                      encoding="utf-8")

            error = io.StringIO()
            with redirect_stderr(error), self.assertRaises(SystemExit):
                champion_main([
                    "--run", str(candidate_run), "--other-run", str(other_run),
                    "--shortlist", "1", "--deal-sets", "1",
                    "--founders-dir", str(founders),
                ])
            self.assertIn("held-out provenance is unknown", error.getvalue())

            observed_groups = []

            def fake_benchmark(_candidate, opponents, deals, domain, _workers, **_kwargs):
                observed_groups.extend(opponent.get("benchmark_group", "")
                                       for opponent in opponents)
                return {"bb_per_100": 1.0, "ci95": None, "deals": deals,
                        "sessions": 1, "by_opponent_group": {}}

            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(io.StringIO()):
                result = champion_main([
                    "--run", str(candidate_run), "--other-run", str(other_run),
                    "--allow-unverified-heldout", "--shortlist", "1", "--deal-sets", "1",
                    "--founders-dir", str(founders),
                ])
            self.assertEqual(result, 0)
            report = json.loads((candidate_run / "champion.json").read_text(encoding="utf-8"))
            self.assertEqual(report["held_out_provenance"], "unverified")
            self.assertIn("UNVERIFIED", (candidate_run / "champion.md").read_text(encoding="utf-8"))
            self.assertTrue(any(group.startswith("unverified held-out")
                                for group in observed_groups))

    def test_bench_rejects_both_held_out_options(self):
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            bench_main(["calling-station", "--other-run", "run-a", "--fossils", "run-b"])
        self.assertIn("--other-run and --fossils cannot be used together", error.getvalue())

    def test_champion_uses_configurable_stage_budgets_and_one_frozen_panel(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate"
            other_run = root / "other"
            founders = root / "no-founders"
            candidate_run.mkdir()
            other_run.mkdir()
            founders.mkdir()
            (candidate_run / "run.json").write_text(json.dumps({"seed": 10}), encoding="utf-8")
            (other_run / "run.json").write_text(json.dumps({"seed": 20}), encoding="utf-8")
            candidate = {"id": "candidate-1", "generation": 4, "hands": 1000,
                         "shrunk_score": 2.0, "phenotype": dict(REFERENCE_GENES)}
            other_rows = [{"id": f"other-{generation}", "generation": generation,
                           "phenotype": dict(REFERENCE_GENES)}
                          for generation in range(20)]
            (candidate_run / "fossils.jsonl").write_text(json.dumps(candidate) + "\n",
                                                          encoding="utf-8")
            (other_run / "fossils.jsonl").write_text(
                "\n".join(json.dumps(row) for row in other_rows) + "\n", encoding="utf-8")

            calls = []

            def fake_benchmark(candidate_spec, opponents, deals, domain, workers,
                               session_hands):
                calls.append((deals, domain, workers, len(opponents), session_hands))
                return {"bb_per_100": 1.0 if domain == "shortlist-v1" else 2.0,
                        "ci95": None, "deals": deals, "sessions": 1,
                        "by_opponent_group": {}}

            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(io.StringIO()):
                result = champion_main([
                    "--run", str(candidate_run), "--other-run", str(other_run),
                    "--founders-dir", str(founders), "--shortlist", "1",
                    "--shortlist-deal-sets", "3", "--final-deal-sets", "5",
                ])
            self.assertEqual(result, 0)
            self.assertEqual([row[:3] for row in calls],
                             [(3, "shortlist-v1", 2), (5, "final-v1", 2)])
            self.assertEqual(calls[0][3], len(BASELINE_NAMES) + MAX_HELD_OUT_FOSSILS)
            self.assertEqual(calls[1][3], calls[0][3])
            payload = json.loads((candidate_run / "champion.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["held_out_fossils_used"], MAX_HELD_OUT_FOSSILS)
            self.assertEqual(payload["shortlist_deal_sets"], 3)
            self.assertEqual(payload["final_deal_sets"], 5)

    def test_champion_defaults_use_a_stratified_pool_and_three_finalists(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate_run = root / "candidate"
            other_run = root / "other"
            founders = root / "no-founders"
            candidate_run.mkdir()
            other_run.mkdir()
            founders.mkdir()
            (candidate_run / "run.json").write_text(json.dumps({"seed": 1}), encoding="utf-8")
            (other_run / "run.json").write_text(json.dumps({"seed": 2}), encoding="utf-8")
            candidates = [{"id": f"candidate-{index}", "generation": index,
                           "hands": 1000, "shrunk_score": float(index),
                           "phenotype": dict(REFERENCE_GENES,
                                              pf_open_early=index / 12)}
                          for index in range(12)]
            other = {"id": "held-out", "generation": 0,
                     "phenotype": dict(REFERENCE_GENES)}
            (candidate_run / "fossils.jsonl").write_text(
                "\n".join(json.dumps(row) for row in candidates) + "\n", encoding="utf-8")
            (other_run / "fossils.jsonl").write_text(json.dumps(other) + "\n", encoding="utf-8")
            calls = []

            def fake_benchmark(candidate_spec, opponents, deals, domain, workers,
                               session_hands):
                calls.append((deals, domain, workers, session_hands))
                return {"bb_per_100": 1.0, "ci95": None, "deals": deals,
                        "sessions": 1, "by_opponent_group": {}}

            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(champion_main([
                    "--run", str(candidate_run), "--other-run", str(other_run),
                    "--founders-dir", str(founders),
                ]), 0)
            self.assertEqual(len(calls), 12 + DEFAULT_CHAMPION_SHORTLIST)
            self.assertEqual(calls[:12], [
                (CHAMPION_DEFAULT_DEAL_SETS, "shortlist-v1", 2,
                 CHAMPION_VALIDATION_SESSION_HANDS)
            ] * 12)
            self.assertEqual(calls[12:], [
                (CHAMPION_FINAL_DEFAULT_DEAL_SETS, "final-v1", 2,
                 CHAMPION_FINAL_SESSION_HANDS)
            ] * DEFAULT_CHAMPION_SHORTLIST)
            payload = json.loads((candidate_run / "champion.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["pool_size"], 12)
            self.assertEqual(len(payload["validation_table"]), 12)
            self.assertEqual(len(payload["final_table"]), DEFAULT_CHAMPION_SHORTLIST)

    def test_champion_default_budget_fits_one_hour_at_stated_throughput(self):
        founder_count = len(_load_founders(Path(__file__).parents[1] / "founders"))
        opponent_groups = len(BASELINE_NAMES) + founder_count + MAX_HELD_OUT_FOSSILS
        validation_calls = (DEFAULT_CHAMPION_POOL_SIZE * CHAMPION_DEFAULT_DEAL_SETS
                            * BENCHMARK_TABLE_SIZE * opponent_groups)
        final_calls = (DEFAULT_CHAMPION_SHORTLIST * CHAMPION_FINAL_DEFAULT_DEAL_SETS
                       * BENCHMARK_TABLE_SIZE * opponent_groups)
        total_seconds = (validation_calls + final_calls) / 250
        self.assertLess(total_seconds, 90 * 60)
        self.assertGreater(total_seconds, 60 * 60)
        self.assertGreaterEqual(CHAMPION_DEFAULT_DEAL_SETS // CHAMPION_VALIDATION_SESSION_HANDS,
                                MIN_CI_SESSIONS)
        self.assertGreaterEqual(CHAMPION_FINAL_DEFAULT_DEAL_SETS // CHAMPION_FINAL_SESSION_HANDS,
                                MIN_CI_SESSIONS)


if __name__ == "__main__":
    unittest.main()
