import io
import json
import random
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evopoker.baselines import BASELINE_NAMES, BaselinePolicy, REFERENCE_GENES
from evopoker.benchmark import (
    BENCHMARK_TABLE_SIZE,
    CHAMPION_PLAYOFF_FINALISTS,
    CHAMPION_PLAYOFF_STAGE1_DEAL_SETS,
    CHAMPION_PLAYOFF_STAGE2_DEAL_SETS,
    CHAMPION_PLAYOFF_STAGE3_DEAL_SETS,
    MIN_CI_SESSIONS,
    MIXED_TABLE_OPPONENT_COUNT,
    run_benchmark,
    run_mixed_table_benchmark,
)
from evopoker.policy import GenomePolicy
from evopoker.poker_cli import MAX_HELD_OUT_FOSSILS, _load_founders, champion_main
from evopoker.poker_cli import (
    _assert_unseen_panel_disjoint,
    _rank_panel_group_standard_errors,
    _paired_difference_ci,
    _paired_rank_gap,
    _rank_panel_summary,
    _rank_panel_session_results,
    _student_t_critical_95,
    _training_panel_members,
)
from evopoker.saved_bot_adapter import SavedBotPolicy, translate_observation
from evopoker.unseen import UNSEEN_FAMILIES, UNSEEN_PANEL_VERSION, unseen_panel
from pokerbot.state import Observation


class ChampionPlayoffTests(unittest.TestCase):
    def test_mixed_table_benchmark_rotates_candidate_through_each_seat(self):
        candidate = {"kind": "genome", "id": "candidate", "phenotype": dict(REFERENCE_GENES)}
        opponents = [{"kind": "baseline", "id": name, "name": name}
                     for name in ("tag", "lag", "maniac", "limp-punisher")]
        calls = []

        def fake_play_hand(policies, ids, stack_bb, button, seed):
            candidate_seat = next(index for index, policy in enumerate(policies)
                                  if isinstance(policy, GenomePolicy))
            seat_names = tuple(policy.name if isinstance(policy, BaselinePolicy)
                               else "candidate" for policy in policies)
            left = policies[(candidate_seat - 1) % len(policies)].name
            right = policies[(candidate_seat + 1) % len(policies)].name
            calls.append((candidate_seat, button, seed, seat_names,
                          frozenset((left, right))))
            net = [-0.5] * len(policies)
            net[candidate_seat] = 2.0
            fields = ("hands", "vpip_hands", "pfr_hands", "bets", "raises", "calls",
                      "folds_to_bet", "faced_bet", "saw_flop", "showdowns",
                      "showdown_wins", "bb_won_showdown")
            stats = [{key: 0 for key in fields} for _ in policies]
            return net, stats

        with patch("evopoker.benchmark.play_hand", side_effect=fake_play_hand):
            result = run_mixed_table_benchmark(candidate, opponents, 4,
                                               "mixed-test", workers=1,
                                               session_hands=4)
        self.assertEqual(result["table_size"], 5)
        self.assertEqual(result["deals"], 4)
        self.assertEqual(result["bb_per_100"], 200.0)
        self.assertEqual([seat for seat, _button, _seed, _names, _neighbors in calls[:5]],
                         list(range(5)))
        self.assertEqual(calls[0][2], calls[1][2])
        seat_counts = Counter((name, seat)
                              for _candidate_seat, _button, _seed, names, _neighbors in calls
                              for seat, name in enumerate(names) if name != "candidate")
        for name in ("tag", "lag", "maniac", "limp-punisher"):
            self.assertEqual({seat_counts[name, seat] for seat in range(5)}, {4})
        neighbor_counts = Counter(neighbors for *_prefix, neighbors in calls)
        self.assertEqual(set(neighbor_counts.values()), {5})

    def test_two_run_playoff_uses_shared_stages_and_separate_final_panels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a, run_b, output, founders = (root / name for name in
                                               ("run-a", "run-b", "output", "founders"))
            for run, seed, fossil_id in ((run_a, 101, "alpha"), (run_b, 202, "beta")):
                run.mkdir()
                (run / "run.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
                (run / "fossils.jsonl").write_text(json.dumps({
                    "id": fossil_id, "generation": 50, "hands": 1000,
                    "shrunk_score": 1.0, "phenotype": dict(REFERENCE_GENES),
                }) + "\n", encoding="utf-8")
            founders.mkdir()
            (founders / "duplicates.json").write_text(json.dumps({"founders": [
                {"name": "same-name", "phenotype": dict(REFERENCE_GENES)},
                {"name": "same-name", "phenotype": dict(REFERENCE_GENES, pf_open_early=0.7)},
            ]}), encoding="utf-8")

            calls = []

            def fake_benchmark(candidate, opponents, deals, domain, workers, session_hands):
                calls.append((candidate["id"], tuple(row.get("benchmark_group", row["name"])
                                                       for row in opponents),
                              deals, domain, workers, session_hands))
                score = 10.0 if candidate["id"].startswith("B/") and domain == "playoff-stage2-v1" else 1.0
                session_results = [
                    {"start_deal": start, "deal_count": min(session_hands, deals - start),
                     "by_opponent_group": {group: score for group in calls[-1][1]}}
                    for start in range(0, deals, session_hands)
                ]
                return {"bb_per_100": score, "ci95": None, "deals": deals,
                        "sessions": 1, "win_rate": 0.5, "by_opponent_group": {
                            group: {"bb_per_100": score, "ci95": None,
                                    "win_rate": 0.5}
                            for group in calls[-1][1]},
                        "session_results": session_results}

            def fake_mixed(candidate, opponents, deals, domain, workers, session_hands):
                return {"bb_per_100": 2.0, "ci95": None, "deals": deals,
                        "sessions": 1, "win_rate": 0.6,
                        "opponent_group": "mixed / tag + lag + maniac + limp-punisher"}

            with patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                    patch("evopoker.poker_cli.run_mixed_table_benchmark",
                          side_effect=fake_mixed), redirect_stdout(io.StringIO()):
                self.assertEqual(champion_main([
                    "--runs", str(run_a), str(run_b), "--out", str(output),
                    "--pool-size", "1", "--stage2-finalists", "2",
                    "--stage1-deal-sets", "2", "--stage2-deal-sets", "3",
                    "--stage3-deal-sets", "4", "--stage1-session-hands", "1",
                    "--stage2-session-hands", "1", "--stage3-session-hands", "1",
                    "--workers", "1", "--founders-dir", str(founders),
                ]), 0)

            report = json.loads((output / "champion.json").read_text(encoding="utf-8"))
            self.assertEqual(report["selected_id"], "B/beta")
            self.assertEqual(report["rank_panel"], "both")
            self.assertEqual(report["unseen_opponent_count"], 12)
            self.assertTrue(report["unseen_panel"]["identity_disjoint_from_training_panel"])
            self.assertFalse(report["unseen_panel"]["provenance_complete"])
            self.assertTrue(report["unseen_panel"]["provenance_incomplete_reasons"])
            self.assertEqual(report["unseen_panel"]["version"], UNSEEN_PANEL_VERSION)
            fingerprints = report["unseen_panel"]["behavioural_fingerprints"]
            self.assertEqual(len(fingerprints["training_baselines"]), 2 * len(BASELINE_NAMES))
            self.assertEqual(len(fingerprints["unseen_groups"]), 12)
            self.assertTrue(all(row["nearest_baseline_euclidean_distance"] is not None
                                for row in fingerprints["unseen_groups"]))
            self.assertEqual(report["group_weighting"]["unseen_ranking_group_cap_bb_per_100"],
                             500.0)
            self.assertEqual(len(report["stage2_paired_gaps"]), 1)
            self.assertEqual(report["stage2_paired_gaps"][0]["sessions"], 3)
            self.assertEqual(report["stage2_paired_gaps"][0]["ci95_status"],
                             f"unavailable_fewer_than_{MIN_CI_SESSIONS}_sessions")
            self.assertEqual(report["seed_domains"], {
                "stage1": "playoff-stage1-v1", "stage2": "playoff-stage2-v1",
                "stage3": "playoff-stage3-v1"})
            self.assertEqual(report["stage3"]["candidate_id"], "B/beta")
            self.assertEqual(report["opposite_run_fossil_count"], 1)
            self.assertEqual(report["common_founder_count"], 2)
            self.assertEqual(report["common_opponent_count"], len(BASELINE_NAMES) + 2)
            stage1_calls = [row for row in calls if row[3] == "playoff-stage1-v1"]
            stage2_calls = [row for row in calls if row[3] == "playoff-stage2-v1"]
            self.assertEqual(len(stage1_calls), 2)
            self.assertEqual(len(stage2_calls), 2)
            self.assertEqual(stage1_calls[0][1], stage1_calls[1][1])
            self.assertEqual(stage1_calls[0][1], stage2_calls[0][1])
            self.assertTrue(any(group.startswith("common /") for group in stage1_calls[0][1]))
            self.assertTrue(any(group.startswith("unseen /") for group in stage1_calls[0][1]))
            self.assertTrue(any(group.startswith("unseen /") for group in stage2_calls[0][1]))
            markdown = (output / "champion.md").read_text(encoding="utf-8")
            self.assertIn("Stage 2 common-panel diagnostic", markdown)
            self.assertIn("Stage 2 paired gaps", markdown)
            self.assertIn("Unseen panel provenance", markdown)
            self.assertIn("Behavioural fingerprints", markdown)
            self.assertIn("Stage 1 screens using that same panel", markdown)
            self.assertIn("Aggregate:", markdown)
            self.assertIn("opposite-run held-out fossils", markdown)
            self.assertIn("aggressive mixed table", markdown)

    def test_rank_panel_controls_stage1_stage2_winner_and_stage3_metric(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a, run_b = root / "run-a", root / "run-b"
            founders = Path(__file__).parents[1] / "founders"
            for run, seed in ((run_a, 101), (run_b, 202)):
                run.mkdir()
                (run / "run.json").write_text(json.dumps({
                    "seed": seed,
                    "config": {
                        "ecology": {"baseline_zoo": list(BASELINE_NAMES)},
                        "founders": {"directory": str(founders)},
                    },
                }), encoding="utf-8")
            records_a = [
                {"id": "a", "name": "common winner", "generation": 50,
                 "hands": 1000, "shrunk_score": 1.0, "phenotype": dict(REFERENCE_GENES)},
                {"id": "a2", "name": "unseen winner", "generation": 60,
                 "hands": 1000, "shrunk_score": 1.0,
                 "phenotype": dict(REFERENCE_GENES, pf_open_late=0.341)},
            ]
            records_b = [{
                "id": "b", "name": "both winner", "generation": 55,
                "hands": 1000, "shrunk_score": 1.0,
                "phenotype": dict(REFERENCE_GENES, pf_open_late=0.342),
            }]
            for run, records in ((run_a, records_a), (run_b, records_b)):
                (run / "fossils.jsonl").write_text(
                    "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

            panel_scores = {"a": (100.0, 0.0), "a2": (0.0, 100.0), "b": (60.0, 60.0)}
            calls = []

            def fake_benchmark(candidate, opponents, deals, domain, workers, session_hands):
                source_id = (candidate.get("source_fossil_id")
                             or str(candidate.get("id", "")).split("/")[-1])
                common_score, unseen_score = panel_scores.get(source_id, (1.0, 1.0))
                group_values = {}
                for opponent in opponents:
                    group = opponent.get("benchmark_group", opponent.get("name", "unknown"))
                    if str(group).startswith("common /"):
                        group_values[group] = common_score
                    elif str(group).startswith("unseen /"):
                        group_values[group] = unseen_score
                    else:
                        group_values[group] = 1.0
                calls.append((source_id, domain, tuple(group_values)))
                session = {"start_deal": 0, "deal_count": deals,
                           "by_opponent_group": group_values}
                return {
                    "seed_domain": domain, "bb_per_100": 0.0, "ci95": None,
                    "deals": deals, "sessions": 1, "win_rate": 0.5,
                    "by_opponent_group": {
                        group: {"bb_per_100": value, "ci95": None,
                                "win_rate": 0.5, "sessions": 1}
                        for group, value in group_values.items()
                    },
                    "session_results": [session],
                }

            def fake_mixed(candidate, opponents, deals, domain, workers, session_hands):
                return {"bb_per_100": 0.0, "ci95": None, "deals": deals,
                        "sessions": 1, "win_rate": 0.5,
                        "opponent_group": "mixed / synthetic"}

            expected = {
                "common": ("A/a", 100.0),
                "unseen": ("A/a2", 100.0),
                "both": ("B/b", 60.0),
            }
            for panel, (candidate_id, stage3_metric) in expected.items():
                output = root / f"output-{panel}"
                calls.clear()
                with self.subTest(panel=panel), \
                        patch("evopoker.poker_cli.run_benchmark", side_effect=fake_benchmark), \
                        patch("evopoker.poker_cli.run_mixed_table_benchmark",
                              side_effect=fake_mixed), redirect_stdout(io.StringIO()):
                    self.assertEqual(champion_main([
                        "--runs", str(run_a), str(run_b), "--out", str(output),
                        "--pool-size", "2", "--stage2-finalists", "3",
                        "--stage1-deal-sets", "1", "--stage2-deal-sets", "1",
                        "--stage3-deal-sets", "1", "--stage1-session-hands", "1",
                        "--stage2-session-hands", "1", "--stage3-session-hands", "1",
                        "--workers", "1", "--founders-dir", str(founders),
                        "--rank-panel", panel,
                    ]), 0)
                report = json.loads((output / "champion.json").read_text(encoding="utf-8"))
                self.assertEqual(report["selected_id"], candidate_id)
                self.assertEqual(report["stage3"]["rank_metric"]["rank_panel"], panel)
                self.assertEqual(report["stage3"]["rank_metric"]["bb_per_100"], stage3_metric)
                self.assertEqual(report["stage1_table"][0]["rank_metric"]["rank_panel"], panel)
                stage1_groups = next(groups for _source, domain, groups in calls
                                     if domain == "playoff-stage1-v1")
                self.assertEqual(any(group.startswith("common /") for group in stage1_groups),
                                 panel in {"common", "both"})
                self.assertEqual(any(group.startswith("unseen /") for group in stage1_groups),
                                 panel in {"unseen", "both"})

    def test_default_playoff_hand_budget_is_about_1_39_million(self):
        founder_count = len(_load_founders(Path(__file__).parents[1] / "founders"))
        baseline_and_founders = len(BASELINE_NAMES) + founder_count
        unseen_groups = len(UNSEEN_FAMILIES) * 2 + 2 + 2
        stage2 = (CHAMPION_PLAYOFF_FINALISTS * CHAMPION_PLAYOFF_STAGE2_DEAL_SETS
                  * BENCHMARK_TABLE_SIZE * (baseline_and_founders + unseen_groups))
        stage3_common = CHAMPION_PLAYOFF_STAGE3_DEAL_SETS * BENCHMARK_TABLE_SIZE * baseline_and_founders
        stage3_unseen = CHAMPION_PLAYOFF_STAGE3_DEAL_SETS * BENCHMARK_TABLE_SIZE * unseen_groups
        stage3_heldout = CHAMPION_PLAYOFF_STAGE3_DEAL_SETS * BENCHMARK_TABLE_SIZE * MAX_HELD_OUT_FOSSILS
        stage3_mixed = CHAMPION_PLAYOFF_STAGE3_DEAL_SETS * (MIXED_TABLE_OPPONENT_COUNT + 1)
        # The real default uses 24 candidates in each of its two run pools.
        stage1 = ((24 * 2) * CHAMPION_PLAYOFF_STAGE1_DEAL_SETS * BENCHMARK_TABLE_SIZE
                  * (baseline_and_founders + unseen_groups))
        total = stage1 + stage2 + stage3_common + stage3_unseen + stage3_heldout + stage3_mixed
        self.assertGreater(total, 1_385_000)
        self.assertLess(total, 1_400_000)
        self.assertGreater(total / 250 / 60, 90)
        self.assertLess(total / 250 / 60, 95)

    def test_unseen_panel_is_deterministic_and_has_stacks_and_mixed_lineups(self):
        first, first_provenance = unseen_panel()
        second, second_provenance = unseen_panel()
        self.assertEqual(first, second)
        self.assertEqual(first_provenance, second_provenance)
        self.assertEqual(first_provenance["version"], UNSEEN_PANEL_VERSION)
        self.assertEqual(first_provenance["stack_depths_bb"], [100.0, 40.0])
        self.assertEqual(len(first), len(UNSEEN_FAMILIES) * 2 + 4)
        lineups = [spec for spec in first if spec["kind"] == "lineup"]
        self.assertEqual(len(lineups), 2)
        self.assertEqual({spec["stack_bb"] for spec in lineups}, {40.0, 100.0})
        self.assertTrue(all(len(spec["opponents"]) == 5 for spec in lineups))
        self.assertEqual(len({row["seed"] for row in first_provenance["families"]
                              if row["seed"] is not None}), len(UNSEEN_FAMILIES))

    def test_unseen_panel_disjointness_checks_policy_and_genome_identity(self):
        panel, _provenance = unseen_panel()
        baseline_training = [{"kind": "baseline", "id": "train:tag", "name": "tag"}]
        _assert_unseen_panel_disjoint(panel, baseline_training)
        same_member = next(spec for spec in panel if spec["kind"] == "unseen")
        with self.assertRaisesRegex(ValueError, "identity collides"):
            _assert_unseen_panel_disjoint(panel, [same_member])
        genome = {"kind": "genome", "id": "genome", "phenotype": dict(REFERENCE_GENES)}
        with self.assertRaisesRegex(ValueError, "identity collides"):
            _assert_unseen_panel_disjoint([genome], [dict(genome)])

    def test_unreadable_training_sources_make_provenance_incomplete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a, run_b = root / "run-a", root / "run-b"
            run_a.mkdir()
            run_b.mkdir()
            missing_founders = root / "missing-founders"
            (run_b / "run.json").write_text(json.dumps({
                "config": {
                    "ecology": {"baseline_zoo": []},
                    "founders": {"directory": str(missing_founders)},
                },
            }), encoding="utf-8")
            _members, _sources, complete, reasons = _training_panel_members(
                [run_a, run_b], [])
        self.assertFalse(complete)
        self.assertTrue(any("run A run.json is missing" in reason for reason in reasons))
        self.assertTrue(any("run B founder pool is missing or unreadable" in reason
                            for reason in reasons))

    def test_rank_panel_aggregation_uses_equal_group_and_panel_means(self):
        synthetic = {"session_results": [
            {"start_deal": 0, "deal_count": 10, "by_opponent_group": {
                "common / baseline zoo / a": 10.0, "common / founder / b": 30.0,
                "unseen / family / a": 0.0, "unseen / lineup / b": 20.0}},
            {"start_deal": 10, "deal_count": 10, "by_opponent_group": {
                "common / baseline zoo / a": -10.0, "common / founder / b": 10.0,
                "unseen / family / a": 20.0, "unseen / lineup / b": 40.0}},
        ]}
        common = _rank_panel_session_results(synthetic, "common")
        unseen = _rank_panel_session_results(synthetic, "unseen")
        both = _rank_panel_session_results(synthetic, "both")
        self.assertEqual([row["bb_per_100"] for row in common], [20.0, 0.0])
        self.assertEqual([row["bb_per_100"] for row in unseen], [10.0, 30.0])
        self.assertEqual([row["bb_per_100"] for row in both], [15.0, 15.0])

    def test_unseen_ranking_caps_group_contributions_and_reports_raw_values(self):
        synthetic = {"session_results": [{
            "start_deal": 0, "deal_count": 10,
            "by_opponent_group": {
                "common / baseline zoo / a": 100.0,
                "unseen / family / extreme": 1000.0,
                "unseen / family / steady": 0.0,
            },
        }]}
        unseen = _rank_panel_session_results(synthetic, "unseen")[0]
        both = _rank_panel_session_results(synthetic, "both")[0]
        self.assertEqual(unseen["unseen_bb_per_100"], 500.0)
        self.assertEqual(unseen["unseen_ranking_bb_per_100"], 250.0)
        self.assertEqual(unseen["bb_per_100"], 250.0)
        self.assertEqual(both["bb_per_100"], 175.0)

    def test_unseen_panel_reports_raw_per_group_standard_errors(self):
        synthetic = {"session_results": [
            {"start_deal": 0, "deal_count": 10,
             "by_opponent_group": {"unseen / family / a": 0.0}},
            {"start_deal": 10, "deal_count": 10,
             "by_opponent_group": {"unseen / family / a": 20.0}},
        ]}
        errors = _rank_panel_group_standard_errors(synthetic)
        self.assertAlmostEqual(errors["unseen / family / a"], 10.0)
        summary = _rank_panel_summary(synthetic, "unseen")
        self.assertAlmostEqual(
            summary["group_standard_errors_bb_per_100"]["unseen / family / a"], 10.0)

    def test_paired_difference_ci_uses_session_level_synthetic_gaps(self):
        summary = _paired_difference_ci([1, 2, 3, 4, 5, 6, 7, 8])
        expected_ci = _student_t_critical_95(7) * (6.0 / 8.0) ** 0.5
        self.assertEqual(summary["mean_bb_per_100"], 4.5)
        self.assertAlmostEqual(summary["ci95"], expected_ci)
        self.assertFalse(summary["ci_includes_zero"])
        self.assertAlmostEqual(_student_t_critical_95(11), 2.200985)
        self.assertGreater(_student_t_critical_95(7), 1.96)
        self.assertAlmostEqual(_student_t_critical_95(200), 1.9719, places=3)
        overlapping = _paired_difference_ci([-1, 1] * 4)
        self.assertEqual(overlapping["mean_bb_per_100"], 0.0)
        self.assertTrue(overlapping["ci_includes_zero"])
        self.assertFalse(overlapping["leader_ahead_on_these_deals"])
        weighted = _paired_difference_ci([1.0] * 8 + [-5.0], [10] * 8 + [1])
        self.assertAlmostEqual(weighted["mean_bb_per_100"], 75.0 / 81.0)

    def test_paired_rank_gap_uses_shared_weighted_synthetic_sessions(self):
        weights = [10] * 7 + [1]

        def row_set(candidate_id, differences):
            return {
                "id": candidate_id, "name": candidate_id,
                "benchmark": {
                    "seed_domain": "paired-gap-synthetic-v1",
                    "session_results": [{
                        "start_deal": sum(weights[:index]), "deal_count": weights[index],
                        "by_opponent_group": {
                            "unseen / synthetic / 100bb": value,
                        },
                    } for index, value in enumerate(differences)],
                },
            }

        leader = row_set("leader", [2.0] * 7 + [-100.0])
        challenger = row_set("challenger", [0.0] * 8)
        leader["rank_metric"] = _rank_panel_summary(leader["benchmark"], "unseen")
        challenger["rank_metric"] = _rank_panel_summary(challenger["benchmark"], "unseen")
        gap = _paired_rank_gap(leader, challenger, "unseen")
        self.assertAlmostEqual(gap["mean_bb_per_100"], 40.0 / 71.0)
        self.assertAlmostEqual(
            gap["mean_bb_per_100"],
            leader["rank_metric"]["bb_per_100"] - challenger["rank_metric"]["bb_per_100"],
        )
        self.assertEqual(gap["sessions"], 8)
        self.assertTrue(gap["ci_includes_zero"])
        self.assertTrue(gap["leader_ahead_on_these_deals"])
        self.assertEqual(gap["status"], "exploratory (same deals that selected the leader; optimistic)")
        self.assertEqual(len(gap["session_results"]), 8)

    def test_disjointness_rejects_family_name_registered_as_training_baseline(self):
        panel, _provenance = unseen_panel()
        family = next(spec for spec in panel if spec["kind"] == "unseen")
        colliding = {**family, "family": "tag"}
        with self.assertRaisesRegex(ValueError, "baseline zoo"):
            _assert_unseen_panel_disjoint([colliding], [
                {"kind": "baseline", "id": "training-tag", "name": "tag"},
            ])

    def test_saved_bot_adapter_accepts_fractional_chip_state(self):
        positions = ("BTN", "SB", "BB", "UTG", "HJ", "CO")
        players = [{
            "id": f"seat-{index}", "position": position,
            "stack": 37.334 if index == 0 else 100.0,
            "in_hand": True, "all_in": False,
            "contribution": 2.334 if index == 0 else 1.0,
        } for index, position in enumerate(positions)]
        engine_observation = {
            "seat": 0, "seat_id": "seat-0", "table_size": 6,
            "position": "HJ", "street": "turn", "hole": (0, 13),
            "board": (2, 15, 28, 41), "pot": 7.334,
            "call_amount": 0.001, "stack": 37.334, "stack_start": 40.0,
            "round_contribution": 2.334, "total_contribution": 2.334,
            "current_bet": 2.335, "min_raise_to": 3.335,
            "max_raise_to": 39.668, "min_raise_size": 1.0,
            "can_raise": True, "players": players,
            "active_opponents": 5, "players_to_act": 3,
            "action_history": (), "rng": random.Random(1),
        }
        translated = translate_observation(engine_observation)
        validated = Observation.from_dict(translated)
        self.assertEqual(validated.to_call, 1)
        self.assertEqual(validated.max_raise_to,
                         validated.current_bet + validated.stack)
        self.assertIn("raise", translated["legal_actions"])
        decision = SavedBotPolicy().decide(engine_observation)
        self.assertIn(decision["action"], {"fold", "check", "call", "raise"})
        if decision["action"] == "raise":
            self.assertLessEqual(decision["raise_to"], engine_observation["max_raise_to"])

    def test_saved_bot_adapter_maps_history_side_pot_and_short_all_in_max(self):
        players = [
            {"id": "hero", "position": "HJ", "stack": 5.999,
             "in_hand": True, "all_in": False, "contribution": 10.004},
            {"id": "villain-1", "position": "UTG", "stack": 10.0,
             "in_hand": True, "all_in": False, "contribution": 39.996},
            {"id": "villain-2", "position": "CO", "stack": 100.0,
             "in_hand": True, "all_in": False, "contribution": 100.0},
            {"id": "villain-3", "position": "BTN", "stack": 100.0,
             "in_hand": True, "all_in": False, "contribution": 0.0},
            {"id": "villain-4", "position": "SB", "stack": 99.5,
             "in_hand": True, "all_in": False, "contribution": 0.5},
            {"id": "villain-5", "position": "BB", "stack": 99.0,
             "in_hand": True, "all_in": False, "contribution": 1.0},
        ]
        observation = {
            "seat": 0, "seat_id": "hero", "table_size": 6,
            "position": "HJ", "street": "preflop", "hole": (12, 25),
            "board": (), "pot": 151.5, "call_amount": 5.0,
            "stack": 5.999, "stack_start": 16.003,
            "round_contribution": 10.004, "total_contribution": 10.004,
            "current_bet": 15.004, "min_raise_to": 25.0,
            "max_raise_to": 16.003, "min_raise_size": 2.0,
            "can_raise": True, "players": players,
            "active_opponents": 5, "players_to_act": 2,
            "action_history": [
                {"street": "preflop", "seat_id": "villain-1", "action": "raise",
                 "current_bet": 8.0, "paid": 8.0, "position": "HJ"},
                {"street": "flop", "seat_id": "villain-2", "action": "bet",
                 "current_bet": 4.0, "paid": 4.0, "position": "UTG+1"},
            ],
            "rng": random.Random(2),
        }
        translated = translate_observation(observation)
        self.assertEqual(translated["position"], "MP")
        self.assertEqual([action["position"] for action in translated["history"]],
                         ["MP", "MP"])
        self.assertEqual(translated["contestable_pot"], 4151)
        self.assertIn("raise", translated["legal_actions"])
        self.assertEqual(translated["min_raise_to"], translated["max_raise_to"])

        with patch("evopoker.saved_bot_adapter._saved_decider",
                   return_value=lambda state: {"action": "raise",
                                               "amount": state["max_raise_to"]}):
            decision = SavedBotPolicy().decide(observation)
        self.assertEqual(decision, {"action": "raise", "raise_to": 16.003})

    def test_benchmark_rotates_persistent_mixed_lineup_order_by_deal(self):
        candidate = {"kind": "genome", "id": "candidate",
                     "phenotype": dict(REFERENCE_GENES)}
        panel, _provenance = unseen_panel()
        lineup = next(spec for spec in panel if spec["kind"] == "lineup")
        lineup = {**lineup, "stack_bb": 40.0}
        observed_orders = []
        observed_stacks = []
        candidate_ids = []
        identity_ids = {}

        def fake_play_hand(policies, ids, stack_bb, button, seed):
            observed_stacks.append(stack_bb)
            candidate_seat = next(index for index, policy in enumerate(policies)
                                  if isinstance(policy, GenomePolicy))
            candidate_ids.append(ids[candidate_seat])
            for seat, policy in enumerate(policies):
                if seat == candidate_seat:
                    continue
                identity = policy.name
                if identity in identity_ids:
                    self.assertEqual(ids[seat], identity_ids[identity])
                else:
                    identity_ids[identity] = ids[seat]
            if candidate_seat == 0:
                observed_orders.append(tuple(
                    policies[(candidate_seat + offset) % len(policies)].name
                    for offset in range(1, len(policies))))
            return [0.0] * len(policies), [{"hands": 0} for _ in policies]

        with patch("evopoker.benchmark.play_hand", side_effect=fake_play_hand):
            run_benchmark(candidate, [lineup], 5, "lineup-rotation-test",
                          workers=1, session_hands=5)
        self.assertEqual(len(observed_orders), 5)
        self.assertEqual(len(set(observed_orders)), 5)
        self.assertEqual(set(candidate_ids), {f"seat-{seat}" for seat in range(6)})
        self.assertEqual(set(observed_orders[0]), {spec["name"] for spec in lineup["opponents"]})
        self.assertEqual(set(observed_stacks), {40.0})

    def test_mode_specific_flags_are_rejected(self):
        cases = (
            ["--runs", "run-a", "run-b"],
            ["--runs", "run-a", "run-b", "--out", "report", "--shortlist", "1"],
            ["--run", "run-a", "--other-run", "run-b", "--stage1-deal-sets", "1"],
        )
        for argv in cases:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    champion_main(argv)
                self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
