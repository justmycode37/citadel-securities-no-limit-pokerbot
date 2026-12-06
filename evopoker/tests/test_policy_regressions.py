import random
import unittest
from unittest.mock import patch

from evopoker.baselines import REFERENCE_GENES
from evopoker.cards import parse_card
from evopoker.engine import play_hand
from evopoker.policy import (GenomePolicy, _facing_cbet, _postflop_in_position,
                              _cached_preflop_call_equity,
                              _postflop_all_in_river_scenarios,
                              _postflop_call_is_terminal, _postflop_call_min_equity,
                              _post_call_effective_spr, _postflop_call_threshold,
                              _postflop_pot_odds, _postflop_spr)


def _cards(text):
    return tuple(parse_card(card) for card in text.split())


def _players(button=0, active=None, stacks=None):
    labels = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]
    positions = [None] * 6
    for offset, label in enumerate(labels):
        positions[(button + offset) % 6] = label
    active = set(range(6)) if active is None else set(active)
    stacks = {} if stacks is None else stacks
    return [{"id": f"seat-{seat}", "position": positions[seat],
             "in_hand": seat in active, "all_in": stacks.get(seat, 100.0) <= 0,
             "stack": stacks.get(seat, 100.0), "contribution": 0.0,
             "round_contribution": 0.0}
            for seat in range(6)]


def _observation(**changes):
    players = _players(active={0, 5})
    result = {
        "seat": 0, "seat_id": "seat-0", "position": "BTN", "street": "flop",
        "hole": _cards("7c 2d"), "board": _cards("As Kh 9s"),
        "call_amount": 2.0, "pot": 10.0, "active_opponents": 1,
        "stack": 98.0, "total_contribution": 2.0, "round_contribution": 0.0,
        "current_bet": 2.0, "min_raise_to": 4.0, "max_raise_to": 100.0,
        "last_bet_size": 2.0, "min_raise_size": 2.0, "can_raise": False,
        "players": players, "action_history": (),
        "preflop_aggressor_id": "seat-5", "opponent_stats": {},
        "rng": random.Random(1),
    }
    result.update(changes)
    return result


class PolicyRegressionTests(unittest.TestCase):
    def test_open_limp_gene_is_first_in_only_and_overlimps_use_call_gene(self):
        genes = dict(REFERENCE_GENES, pf_open_late=1.0, pf_limp=1.0,
                     pf_call_vs_raise=0.14, ada_mix_temperature=0.0,
                     pf_open_size=0.2)
        policy = GenomePolicy(genes)
        first_in = _observation(
            street="preflop", hole=_cards("As Ah"), board=(), position="BTN",
            call_amount=1.0, pot=1.5, stack=99.0, total_contribution=1.0,
            current_bet=1.0, min_raise_to=2.0, max_raise_to=100.0,
            action_history=(), can_raise=True)
        open_limp = policy._preflop_action(first_in, random.Random(1))
        self.assertEqual(open_limp["action"], "call")

        overlimp_policy = GenomePolicy(dict(genes, pf_open_late=0.0))
        behind_limper = dict(first_in, hole=_cards("7s 6s"),
                             action_history=({"street": "preflop", "action": "call"},))
        self.assertEqual(overlimp_policy._preflop_action(behind_limper, random.Random(1))["action"],
                         "fold")
        overlimp_policy.phenotype["pf_call_vs_raise"] = 0.15
        self.assertEqual(overlimp_policy._preflop_action(behind_limper, random.Random(1))["action"],
                         "call")

        # A qualifying hand in a limped pot isolates larger than its first-in open.
        iso = policy._preflop_action(dict(first_in, action_history=(
            {"street": "preflop", "action": "call"},)), random.Random(1))
        self.assertEqual(iso["action"], "raise")
        self.assertAlmostEqual(iso["raise_to"], 3.6)

    def test_sb_overlimp_uses_blind_defense_gene(self):
        obs = _observation(
            street="preflop", hole=_cards("7s 6s"), board=(), position="SB",
            call_amount=1.0, pot=2.5, stack=99.0, total_contribution=0.5,
            current_bet=1.0, min_raise_to=2.0, max_raise_to=100.0,
            action_history=({"street": "preflop", "action": "call"},), can_raise=True)
        genes = dict(REFERENCE_GENES, pf_open_sb=0.0, pf_bb_defend=0.0,
                     pf_call_vs_raise=1.0, pf_short_jam=0.0)
        policy = GenomePolicy(genes)
        self.assertEqual(policy._preflop_action(obs, random.Random(2))["action"], "fold")
        policy.phenotype["pf_bb_defend"] = 1.0
        self.assertEqual(policy._preflop_action(obs, random.Random(2))["action"], "call")

    def test_limped_pot_keeps_short_stack_jams_and_calls_when_raise_is_closed(self):
        obs = _observation(
            street="preflop", hole=_cards("7s 7d"), board=(), position="BTN",
            call_amount=1.0, pot=2.5, stack=11.0, total_contribution=1.0,
            current_bet=1.0, min_raise_to=2.0, max_raise_to=12.0,
            action_history=({"street": "preflop", "action": "call"},), can_raise=True)
        genes = dict(REFERENCE_GENES, pf_open_late=0.0, pf_short_jam=0.0)
        policy = GenomePolicy(genes)
        self.assertNotEqual(policy._preflop_action(obs, random.Random(2))["action"], "all_in")
        policy.phenotype["pf_short_jam"] = 1.0
        self.assertEqual(policy._preflop_action(obs, random.Random(2))["action"], "all_in")

        deep = dict(obs, stack=99.0, total_contribution=1.0, can_raise=False)
        policy.phenotype["pf_open_late"] = 1.0
        self.assertEqual(policy._preflop_action(deep, random.Random(2))["action"], "call")

    def test_all_in_river_prices_pending_fold_and_call_cases(self):
        players = [
            {"id": "hero", "in_hand": True, "all_in": False, "stack": 10.0,
             "contribution": 0.0, "round_contribution": 0.0},
            {"id": "bettor", "in_hand": True, "all_in": True, "stack": 0.0,
             "contribution": 10.0, "round_contribution": 10.0},
            {"id": "pending", "in_hand": True, "all_in": False, "stack": 90.0,
             "contribution": 0.0, "round_contribution": 0.0},
        ]
        obs = _observation(
            street="river", hole=_cards("2c 2d"), board=_cards("As Ah Ad Ac 2s"),
            seat_id="hero", call_amount=10.0, stack=10.0, pot=10.0,
            total_contribution=0.0, current_bet=10.0, active_opponents=2,
            players=players, can_raise=False,
            opponent_stats={
                "bettor": {"hands": 100, "vpip": 0.05, "pfr": 0.15},
                "pending": {"hands": 100, "faced_bet": 4,
                            "folds_to_bet": 1, "fold_to_bet": 0.25,
                            "vpip": 0.9, "pfr": 0.8},
            },
            action_history=())
        scenarios = _postflop_all_in_river_scenarios(obs, 10.0)
        self.assertIsNotNone(scenarios)
        self.assertTrue(_postflop_call_is_terminal(obs))
        call_probability = 1.0 - (1.0 + 8 * 0.5) / 12.0
        expected_eligible_pot = 20.0 + 10.0 * call_probability
        self.assertAlmostEqual(_postflop_pot_odds(obs), 10.0 / expected_eligible_pot)

        seen_ranges = []

        def case_equity(_hole, _board, opponents, _range, _draw_respect):
            seen_ranges.append(_range)
            return 0.60 if opponents == 1 else 0.20

        genes = dict(REFERENCE_GENES, post_call_margin=1.0,
                     post_commit_spr=0.0, post_raise_threshold=1.0,
                     agg_float=0.0, agg_semibluff=0.0, agg_river_bluff=0.0,
                     ada_mix_temperature=1.0, ada_model_weight=1.0)
        with patch("evopoker.policy.postflop_equity", side_effect=case_equity):
            policy = GenomePolicy(genes)
            expected_equity = policy._equity_for_call_observation(obs)
            self.assertLess(expected_equity, _postflop_pot_odds(obs))
            expected_bettor_range = (0.28 - 0.05) * 2.2 + (0.15 - 0.10) * 0.35
            self.assertTrue(seen_ranges)
            self.assertTrue(all(abs(value - expected_bettor_range) < 1e-9
                                for value in seen_ranges))
            self.assertEqual(policy._postflop_action(obs, random.Random(2))["action"], "fold")

            class SelectCallRandom(random.Random):
                def random(self):
                    return 0.0

            softmax = policy._softmax_mix({"action": "fold"}, obs,
                                          SelectCallRandom(3), allow_call=None)
            self.assertEqual(softmax["action"], "fold")

            class FirstChoiceRandom(random.Random):
                def random(self):
                    return 0.0

                def choice(self, choices):
                    return choices[0]

            misclick = GenomePolicy(genes, load_noise=1.0).decide(
                dict(obs, rng=FirstChoiceRandom(4)))
            self.assertEqual(misclick["action"], "fold")

    def test_all_in_river_enumerates_each_pending_player_independently(self):
        players = [
            {"id": "hero", "in_hand": True, "all_in": False, "stack": 10.0,
             "contribution": 0.0, "round_contribution": 0.0},
            {"id": "bettor", "in_hand": True, "all_in": True, "stack": 0.0,
             "contribution": 10.0, "round_contribution": 10.0},
            {"id": "short-pending", "in_hand": True, "all_in": False, "stack": 4.0,
             "contribution": 0.0, "round_contribution": 0.0},
            {"id": "deep-pending", "in_hand": True, "all_in": False, "stack": 30.0,
             "contribution": 0.0, "round_contribution": 0.0},
        ]
        obs = _observation(
            street="river", seat_id="hero", call_amount=10.0, stack=10.0,
            pot=10.0, current_bet=10.0, players=players, can_raise=False,
            opponent_stats={"short-pending": {
                "hands": 100, "faced_bet": 1, "folds_to_bet": 1,
            }},
        )
        scenarios = _postflop_all_in_river_scenarios(obs, 10.0)
        self.assertIsNotNone(scenarios)
        self.assertEqual(len(scenarios), 4)
        self.assertAlmostEqual(sum(row[0] for row in scenarios), 1.0)
        short_call_probability = 1.0 - (1.0 + 4.0) / 9.0
        expected_eligible_pot = 20.0 + 4.0 * short_call_probability + 10.0 * 0.5
        self.assertAlmostEqual(_postflop_pot_odds(obs), 10.0 / expected_eligible_pot)

    def test_position_uses_active_postflop_action_order(self):
        players = _players(button=0)
        self.assertFalse(_postflop_in_position({
            "seat_id": "seat-4", "position": "HJ", "players": players}))
        self.assertFalse(_postflop_in_position({
            "seat_id": "seat-5", "position": "CO", "players": players}))
        self.assertTrue(_postflop_in_position({
            "seat_id": "seat-0", "position": "BTN", "players": players}))

        # CO becomes last to act when the button folds; HJ only does so when
        # both the CO and button are out of the hand.
        players[0]["in_hand"] = False
        self.assertTrue(_postflop_in_position({
            "seat_id": "seat-5", "position": "CO", "players": players}))
        players[5]["in_hand"] = False
        self.assertTrue(_postflop_in_position({
            "seat_id": "seat-4", "position": "HJ", "players": players}))

        heads_up = [
            {"id": "sb", "position": "SB", "in_hand": True, "all_in": False, "stack": 50.0},
            {"id": "bb", "position": "BB", "in_hand": True, "all_in": False, "stack": 50.0},
        ]
        self.assertTrue(_postflop_in_position({
            "seat_id": "sb", "position": "SB", "players": heads_up}))
        self.assertFalse(_postflop_in_position({
            "seat_id": "bb", "position": "BB", "players": heads_up}))
        all_in_button = _players(button=0, active={0, 1}, stacks={1: 0.0})
        self.assertFalse(_postflop_in_position({
            "seat_id": "seat-0", "position": "BTN", "players": all_in_button}))

    def test_position_gene_uses_current_action_order(self):
        genes = dict(REFERENCE_GENES)
        genes.update(ada_position=1.0, post_call_margin=0.5,
                     post_raise_threshold=1.0, post_commit_spr=0.0,
                     agg_float=0.0, agg_semibluff=0.0)
        policy = GenomePolicy(genes)
        players = _players(button=0, active={0, 1, 4, 5})
        obs = _observation(
            seat=4, seat_id="seat-4", position="HJ", players=players,
            call_amount=3.0, pot=10.0, active_opponents=2,
            stack=100.0, preflop_aggressor_id=None,
            action_history=(), rng=random.Random(4))
        with patch("evopoker.policy.postflop_equity", return_value=0.29):
            out_of_position = policy._postflop_action(obs, random.Random(4))
            players[0]["in_hand"] = False
            players[5]["in_hand"] = False
            obs["active_opponents"] = 1
            in_position = policy._postflop_action(obs, random.Random(4))
        self.assertEqual(out_of_position["action"], "fold")
        self.assertEqual(in_position["action"], "call")

    def test_agg_float_requires_actual_live_cbet_and_moderate_call(self):
        genes = dict(REFERENCE_GENES)
        genes.update(agg_float=1.0, agg_semibluff=0.0, post_commit_spr=0.0,
                     post_call_margin=1.0, post_raise_threshold=1.0)
        policy = GenomePolicy(genes)
        players = _players(button=0, active={0, 1, 5}, stacks={1: 80.0})

        # The actual aggressor (CO) did not bet; SB's small bet cannot be
        # treated as a c-bet merely because CO raised preflop.
        wrong_bettor = _observation(
            players=players, call_amount=2.0, pot=10.0,
            action_history=({"street": "preflop", "seat_id": "seat-5", "action": "raise"},
                            {"street": "flop", "seat_id": "seat-1", "action": "bet"}),
            preflop_aggressor_id="seat-5", rng=random.Random(1))
        with patch("evopoker.policy.postflop_equity", return_value=0.10):
            self.assertEqual(policy._postflop_action(wrong_bettor, random.Random(1))["action"], "fold")

        # The real preflop aggressor makes a non-all-in c-bet and BTN is last
        # to act. A small call can use the float gene.
        valid_cbet = _observation(
            players=_players(button=0, active={0, 5}, stacks={5: 80.0}),
            call_amount=2.0, pot=10.0,
            action_history=({"street": "preflop", "seat_id": "seat-5", "action": "raise"},
                            {"street": "flop", "seat_id": "seat-5", "action": "raise"}),
            preflop_aggressor_id="seat-5", rng=random.Random(1))
        with patch("evopoker.policy.postflop_equity", return_value=0.10):
            self.assertEqual(policy._postflop_action(valid_cbet, random.Random(1))["action"], "call")

        # This call is below one third of the stack, but exceeds the pot before
        # the c-bet (the engine observation's pot already includes that bet).
        oversized = dict(valid_cbet, call_amount=20.0, pot=30.0,
                         stack=98.0, rng=random.Random(1))
        with patch("evopoker.policy.postflop_equity", return_value=0.10):
            self.assertEqual(policy._postflop_action(oversized, random.Random(1))["action"], "fold")

    def test_agg_float_rejects_the_shove_reproduction_and_river(self):
        genes = dict(REFERENCE_GENES)
        genes.update(agg_float=1.0, agg_semibluff=0.0, post_commit_spr=0.0,
                     post_call_margin=1.0, post_raise_threshold=1.0)
        policy = GenomePolicy(genes)
        # BTN's 7c2d faces SB's all-in on As Kh 9s after CO raised preflop.
        players = _players(button=0, active={0, 1}, stacks={1: 0.0})
        shove = _observation(
            players=players, call_amount=98.0, pot=103.0, stack=98.0,
            active_opponents=1, can_raise=False,
            action_history=({"street": "preflop", "seat_id": "seat-5", "action": "raise"},
                            {"street": "flop", "seat_id": "seat-1", "action": "all_in"}),
            preflop_aggressor_id="seat-5", rng=random.Random(1))
        with patch("evopoker.policy.postflop_equity", return_value=0.146):
            self.assertEqual(policy._postflop_action(shove, random.Random(1))["action"], "fold")

        river_history = [{"street": "river", "seat_id": "seat-5", "action": "bet"}]
        river_obs = dict(shove, street="river", action_history=river_history,
                         players=_players(button=0, active={0, 5}, stacks={5: 80.0}))
        self.assertFalse(_facing_cbet(river_obs, river_history, "seat-5", "seat-0"))

    def test_post_commit_spr_controls_jam_or_call_decisions(self):
        def policy_for(commit_spr):
            genes = dict(REFERENCE_GENES)
            genes.update(post_commit_spr=commit_spr, post_call_margin=1.0,
                         post_raise_threshold=1.0, agg_semibluff=0.0,
                         agg_float=0.0)
            return GenomePolicy(genes)

        obs = _observation(
            players=_players(button=0, active={0, 5}, stacks={0: 30.0, 5: 18.0}),
            call_amount=12.0, pot=22.0, stack=30.0, active_opponents=1,
            preflop_aggressor_id=None, action_history=(), can_raise=True,
            rng=random.Random(4))
        obs["players"][5]["round_contribution"] = 12.0
        with patch("evopoker.policy.postflop_equity", return_value=0.55):
            conservative = policy_for(0.0)._postflop_action(obs, random.Random(4))
            committed = policy_for(1.0)._postflop_action(obs, random.Random(4))
            called_off_obs = dict(obs, can_raise=False)
            called_off = policy_for(1.0)._postflop_action(called_off_obs, random.Random(4))
        self.assertEqual(conservative["action"], "fold")
        self.assertEqual(committed["action"], "all_in")
        self.assertEqual(called_off["action"], "call")

        # At the cautious endpoint, a hand just below the gene-scaled quality
        # bar does not commit even though the SPR condition is met.
        shallow_players = _players(button=0, active={0, 5}, stacks={0: 30.0, 5: 2.0})
        shallow_players[5]["round_contribution"] = 2.0
        shallow = dict(obs, players=shallow_players,
                       call_amount=2.0, pot=12.0, stack=30.0)
        with patch("evopoker.policy.postflop_equity", return_value=0.69):
            no_commit = policy_for(0.0)._postflop_action(shallow, random.Random(4))
        self.assertNotEqual(no_commit["action"], "all_in")

    def test_postflop_spr_uses_street_start_stacks_and_pot(self):
        deep_shove_players = _players(button=0, active={0, 1}, stacks={0: 98.0, 1: 0.0})
        deep_shove_players[1]["round_contribution"] = 97.0
        deep_shove = _observation(players=deep_shove_players, stack=98.0,
                                  pot=103.0, call_amount=97.0)
        self.assertAlmostEqual(_postflop_spr(deep_shove, 103.0, 97.0), 97 / 6)

        short_all_in_players = _players(button=0, active={0, 1}, stacks={0: 98.0, 1: 0.0})
        short_all_in_players[1]["round_contribution"] = 2.0
        short_all_in = _observation(players=short_all_in_players, stack=98.0,
                                    pot=12.0, call_amount=2.0)
        self.assertAlmostEqual(_postflop_spr(short_all_in, 12.0, 2.0), 0.2)

        multiway_players = _players(button=0, active={0, 1, 5},
                                    stacks={0: 98.0, 1: 0.0, 5: 100.0})
        multiway_players[1]["round_contribution"] = 2.0
        multiway = _observation(players=multiway_players, stack=98.0,
                                pot=12.0, call_amount=2.0)
        self.assertAlmostEqual(_postflop_spr(multiway, 12.0, 2.0), 9.8)

    def test_draw_credit_uses_effective_stack_left_after_call(self):
        genes = dict(REFERENCE_GENES)
        genes.update(post_draw_respect=1.0, post_call_margin=0.375,
                     post_commit_spr=0.0, post_raise_threshold=1.0,
                     agg_fold_to_pressure=0.0, agg_float=0.0,
                     agg_semibluff=0.0, ada_position=0.0)
        players = _players(button=0, active={0, 1}, stacks={0: 100.0, 1: 0.0})
        players[1]["round_contribution"] = 80.0
        obs = _observation(
            hole=_cards("9c 8c"), board=_cards("7h 6d As Kd"), street="turn",
            players=players, call_amount=80.0, pot=120.0, stack=100.0,
            active_opponents=1, current_bet=80.0, can_raise=False,
            preflop_aggressor_id=None, action_history=(),
        )

        # Street-start SPR is 2.0, but the only bettor is all-in. The prior
        # implied-odds discount changed this 36.2% hand from a fold to a call.
        self.assertAlmostEqual(_postflop_spr(obs, 120.0, 80.0), 2.0)
        self.assertEqual(_post_call_effective_spr(obs, 120.0, 80.0), 0.0)
        with patch("evopoker.policy.postflop_equity", return_value=0.362):
            action = GenomePolicy(genes)._postflop_action(obs, random.Random(4))
        self.assertEqual(action["action"], "fold")

        # A live player still to act must first match the current bet. A
        # short player who can only call all-in has no future chips behind.
        multiway_players = _players(button=0, active={0, 1, 5},
                                    stacks={0: 100.0, 1: 0.0, 5: 50.0})
        multiway_players[1]["round_contribution"] = 80.0
        multiway = dict(obs, players=multiway_players, active_opponents=2)
        self.assertEqual(_post_call_effective_spr(multiway, 120.0, 80.0), 0.0)
        multiway_players[5]["stack"] = 130.0
        self.assertAlmostEqual(_post_call_effective_spr(multiway, 120.0, 80.0),
                               1.0 / 14.0)
        self.assertEqual(_post_call_effective_spr(dict(obs, street="river"), 120.0, 80.0),
                         0.0)

    def test_draw_credit_and_call_margin_are_guarded_on_river_and_low_equity(self):
        self.assertEqual(_postflop_call_threshold(0.01, -0.5), 0.05)
        self.assertEqual(_postflop_call_threshold(0.40, -0.5), 0.20)

        genes = dict(REFERENCE_GENES)
        genes.update(post_draw_respect=1.0, post_call_margin=0.0,
                     post_commit_spr=0.0, post_raise_threshold=1.0,
                     agg_fold_to_pressure=0.0, agg_float=0.0,
                     agg_semibluff=0.0, ada_position=0.0)
        players = _players(button=0, active={0, 5}, stacks={0: 100.0, 5: 90.0})
        players[5]["round_contribution"] = 10.0
        river = _observation(
            hole=_cards("2c 2d"), board=_cards("As Ah Ad Ac 2s"), street="river",
            players=players, call_amount=10.0, pot=1000.0, stack=100.0,
            active_opponents=1, current_bet=10.0, can_raise=False,
            preflop_aggressor_id=None, action_history=(),
        )
        policy = GenomePolicy(genes)
        action = policy._postflop_action(river, random.Random(2))
        self.assertEqual(action["action"], "fold")
        class NoiseRandom(random.Random):
            def random(self):
                return 0.0

            def choice(self, choices):
                return choices[0]

        noisy_action = GenomePolicy(genes, load_noise=1.0).decide(
            dict(river, can_raise=True, rng=NoiseRandom(3)))
        self.assertEqual(noisy_action["action"], "fold")

        # The engine's observation odds use the requested call, but when that
        # exceeds hero's stack the real call price is based on the capped pay.
        short_players = _players(button=0, active={0, 5},
                                 stacks={0: 10.0, 5: 100.0})
        short_players[5]["round_contribution"] = 80.0
        short_players[5]["contribution"] = 80.0
        short_stack = _observation(
            hole=_cards("9c 8c"), board=_cards("7h 6d As Kd"), street="turn",
            players=short_players, call_amount=80.0, pot=80.0, stack=10.0,
            total_contribution=0.0,
            active_opponents=1, current_bet=80.0, pot_odds=0.5, can_raise=False,
            preflop_aggressor_id=None, action_history=(),
        )
        # Only 10 of the opponent's 80 bb wager can be won; the unmatched 70
        # bb is returned, so calling 10 bb into an eligible 10 bb pot needs 50%.
        self.assertAlmostEqual(_postflop_pot_odds(short_stack), 0.5)
        with patch("evopoker.policy.postflop_equity", return_value=0.20):
            short_call = GenomePolicy(genes)._postflop_action(short_stack, random.Random(2))
        self.assertEqual(short_call["action"], "fold")

    def test_terminal_call_requires_near_break_even_equity_on_every_call_path(self):
        genes = dict(REFERENCE_GENES)
        genes.update(post_call_margin=0.0, post_commit_spr=0.0,
                     post_raise_threshold=1.0, agg_float=0.0,
                     agg_semibluff=0.0, agg_river_bluff=0.0,
                     ada_tilt=1.0, ada_mix_temperature=1.0)
        players = _players(button=0, active={0, 5}, stacks={0: 100.0, 5: 0.0})
        players[5]["round_contribution"] = 75.0
        players[5]["contribution"] = 75.0
        players[1]["contribution"] = 50.0  # dead chips in the prior pot
        river = _observation(
            hole=_cards("Jc 2c"), board=_cards("Ac Kd 9h 7s 3c"),
            street="river", players=players, call_amount=75.0, pot=125.0,
            stack=100.0, total_contribution=0.0, current_bet=75.0, can_raise=False,
            preflop_aggressor_id=None, action_history=(),
        )
        self.assertTrue(_postflop_call_is_terminal(river))
        self.assertAlmostEqual(_postflop_pot_odds(river), 0.375)
        self.assertAlmostEqual(_postflop_call_min_equity(river, 0.375, 0.0), 0.345)
        self.assertAlmostEqual(_postflop_call_min_equity(river, 0.375, 1.0), 0.375)

        # Jc2c has only 24.5% equity here: the former half-price floor allowed
        # this call despite its roughly -26 bb modeled EV.
        with patch("evopoker.policy.postflop_equity", return_value=0.245):
            preferred = GenomePolicy(genes)._postflop_action(river, random.Random(1))
        self.assertEqual(preferred["action"], "fold")
        with patch("evopoker.policy.postflop_equity", return_value=0.35):
            tolerated = GenomePolicy(genes)._postflop_action(river, random.Random(1))
        self.assertEqual(tolerated["action"], "call")

        # Tilt can lower the ordinary call margin, but it cannot weaken the
        # terminal break-even price.
        tilted = GenomePolicy(genes)
        tilted.observe_result(-10.0)
        with patch("evopoker.policy.postflop_equity", return_value=0.245):
            self.assertEqual(tilted._postflop_action(river, random.Random(2))["action"], "fold")

        # Softmax sampling cannot reintroduce a call rejected by the same
        # terminal floor. This random stream would select its call alternative
        # if that alternative were permitted.
        class SelectCallRandom(random.Random):
            def __init__(self):
                super().__init__(5)
                self.values = iter((0.0, 0.9))

            def random(self):
                return next(self.values)

        softmax_genes = dict(genes, post_call_margin=0.5)
        with patch("evopoker.policy.postflop_equity", return_value=0.245):
            mixed = GenomePolicy(softmax_genes).decide(
                dict(river, rng=SelectCallRandom()))
        self.assertEqual(mixed["action"], "fold")
        with patch("evopoker.policy.postflop_equity", return_value=0.38):
            permitted_mix = GenomePolicy(softmax_genes).decide(
                dict(river, rng=SelectCallRandom()))
        self.assertEqual(permitted_mix["action"], "call")

        # The genetic-load branch remains the only explicit misclick path, and
        # its call option is priced by the same terminal floor.
        class FirstChoiceRandom(random.Random):
            def random(self):
                return 0.0

            def choice(self, choices):
                return choices[0]

        with patch("evopoker.policy.postflop_equity", return_value=0.245):
            noisy = GenomePolicy(genes, load_noise=1.0).decide(
                dict(river, rng=FirstChoiceRandom(6)))
        self.assertEqual(noisy["action"], "fold")

    def test_preflop_terminal_call_floor_covers_softmax_noise_and_engine_call_fallback(self):
        genes = dict(REFERENCE_GENES)
        genes.update(post_call_margin=0.0, ada_mix_temperature=1.0,
                     agg_fold_to_pressure=0.0)
        players = _players(button=0, active={0, 5}, stacks={0: 32.3, 5: 100.0})
        players[5]["round_contribution"] = 32.3
        players[5]["contribution"] = 32.3
        players[1]["contribution"] = 0.7
        preflop = _observation(
            hole=_cards("3s 2h"), board=(), street="preflop", players=players,
            call_amount=32.3, pot=33.0, stack=32.3, total_contribution=0.0,
            current_bet=32.3, active_opponents=1, can_raise=False,
            preflop_aggressor_id=None, action_history=(),
        )
        self.assertTrue(_postflop_call_is_terminal(preflop))
        self.assertAlmostEqual(_postflop_pot_odds(preflop), 32.3 / 65.3)

        class SelectCallRandom(random.Random):
            def __init__(self):
                super().__init__(145)
                self.values = iter((0.0, 0.9))

            def random(self):
                return next(self.values)

        policy = GenomePolicy(genes)
        with patch.object(GenomePolicy, "_preflop_action", return_value={"action": "call"}), \
                patch.object(GenomePolicy, "_equity_for_call_observation", return_value=0.323):
            rejected_mix = policy.decide(dict(preflop, rng=SelectCallRandom()))
        self.assertEqual(rejected_mix["action"], "fold")

        # A hand over the gene-controlled tolerance remains eligible for the
        # softmax call alternative.
        with patch.object(GenomePolicy, "_preflop_action", return_value={"action": "call"}), \
                patch.object(GenomePolicy, "_equity_for_call_observation", return_value=0.48):
            permitted_mix = policy.decide(dict(preflop, rng=SelectCallRandom()))
        self.assertEqual(permitted_mix["action"], "call")

        class FirstChoiceRandom(random.Random):
            def random(self):
                return 0.0

            def choice(self, choices):
                return choices[0]

        noisy_policy = GenomePolicy(genes, load_noise=1.0)
        with patch.object(GenomePolicy, "_equity_for_call_observation", return_value=0.323):
            noisy = noisy_policy.decide(dict(preflop, rng=FirstChoiceRandom(146)))
        self.assertEqual(noisy["action"], "fold")

        # With raise rights closed, the engine converts an all-in request into
        # a call even though the opponent still has chips. That fallback is
        # subject to the same terminal price floor.
        class NoMixRandom(random.Random):
            def random(self):
                return 1.0

        with patch.object(GenomePolicy, "_preflop_action", return_value={"action": "all_in"}), \
                patch.object(GenomePolicy, "_equity_for_call_observation", return_value=0.323):
            converted = policy.decide(dict(preflop, rng=NoMixRandom(147)))
        self.assertEqual(converted["action"], "fold")

        lazy_policy = GenomePolicy(dict(genes, ada_mix_temperature=0.0))
        with patch.object(GenomePolicy, "_preflop_action", return_value={"action": "fold"}), \
                patch("evopoker.policy._sample_equity", side_effect=AssertionError("eager equity")):
            skipped = lazy_policy.decide(dict(preflop, rng=random.Random(148)))
        self.assertEqual(skipped["action"], "fold")

    def test_six_max_preflop_shove_uses_committed_callers_for_equity_and_price(self):
        genes = dict(REFERENCE_GENES, post_call_margin=0.0,
                     ada_mix_temperature=0.0)
        hero = GenomePolicy(genes)

        class ActionPolicy:
            def __init__(self, shove=False):
                self.shove = shove

            def decide(self, observation):
                if self.shove:
                    return {"action": "all_in"}
                return {"action": "fold" if observation["call_amount"] > 1e-12 else "check"}

        policies = [ActionPolicy() for _ in range(6)]
        policies[3] = ActionPolicy(shove=True)  # UTG jams before HJ acts.
        policies[4] = hero
        sample_calls = []

        def fake_sample(hole, board, opponents, range_strength, samples):
            sample_calls.append((opponents, samples))
            return (0.82 if opponents == 1 else 0.431), 0.0

        with patch.object(GenomePolicy, "_preflop_action", return_value={"action": "call"}), \
                patch("evopoker.policy._sample_equity", side_effect=fake_sample):
            _cached_preflop_call_equity.cache_clear()
            _net, stats, details = play_hand(
                policies, seat_ids=("btn", "sb", "bb", "utg", "hero", "co"),
                stack_bb=100.0, ante_bb=0.0, button=0, seed=32, details=True)

        self.assertEqual(sample_calls, [(1, 1024)])
        self.assertEqual(stats[4]["calls"], 1)
        hero_actions = [action["action"] for action in details["actions"]
                        if action["seat_id"] == "hero"]
        self.assertEqual(hero_actions, ["call"])

    def test_preflop_call_equity_cache_reuses_suited_hand_classes(self):
        policy = GenomePolicy(dict(REFERENCE_GENES))
        players = _players(button=0, active={0, 5}, stacks={0: 50.0, 5: 0.0})
        players[5]["round_contribution"] = 2.0
        first = _observation(
            street="preflop", hole=_cards("As Ks"), board=(), players=players,
            call_amount=2.0, current_bet=2.0, active_opponents=1,
        )
        same_class = dict(first, hole=_cards("Ad Kd"))
        _cached_preflop_call_equity.cache_clear()
        with patch("evopoker.policy._sample_equity", return_value=(0.62, 0.01)) as sample:
            self.assertEqual(policy._equity_for_call_observation(first), 0.62)
            self.assertEqual(policy._equity_for_call_observation(same_class), 0.62)
        self.assertEqual(sample.call_count, 1)

    def test_terminal_unmatchable_raises_are_priced_as_calls(self):
        genes = dict(REFERENCE_GENES)
        genes.update(post_call_margin=0.0, post_commit_spr=0.0,
                     post_raise_threshold=0.0, agg_semibluff=1.0,
                     agg_float=0.0, ada_mix_temperature=1.0)
        players = _players(button=0, active={0, 1, 5},
                           stacks={0: 90.0, 1: 0.0, 5: 10.0})
        players[1]["contribution"] = 30.0
        players[1]["round_contribution"] = 30.0
        players[2]["contribution"] = 70.0  # dead chips make a 100 bb pot
        obs = _observation(
            hole=_cards("9c 8c"), board=_cards("7h 6d As Kd"), street="turn",
            players=players, call_amount=30.0, pot=100.0, stack=90.0,
            total_contribution=0.0, active_opponents=2, current_bet=30.0,
            can_raise=True, preflop_aggressor_id=None, action_history=(),
        )
        self.assertTrue(_postflop_call_is_terminal(obs))
        self.assertAlmostEqual(_postflop_pot_odds(obs), 1.0 / 3.0)

        class ChooseLast(random.Random):
            def random(self):
                return 0.0

            def choice(self, choices):
                return choices[-1]

        class SelectRaiseAlternative(random.Random):
            def __init__(self):
                super().__init__(9)
                self.values = iter((0.0, 0.99))

            def random(self):
                return next(self.values)

        # The draw semi-bluff, softmax raise alternative, and genetic-load
        # all-in option are all unmatched raises here and must not evade the
        # terminal price.
        with patch("evopoker.policy.postflop_equity", return_value=0.25), \
                patch("evopoker.policy._is_draw", return_value=True):
            preferred = GenomePolicy(genes)._postflop_action(obs, ChooseLast(7))
            mixed = GenomePolicy(dict(genes, agg_semibluff=0.0)).decide(
                dict(obs, rng=SelectRaiseAlternative()))
            noisy = GenomePolicy(genes, load_noise=1.0).decide(
                dict(obs, rng=ChooseLast(8)))
        self.assertEqual(preferred["action"], "fold")
        self.assertEqual(mixed["action"], "fold")
        self.assertEqual(noisy["action"], "fold")

    def test_terminal_call_floor_only_changes_calls_with_no_future_betting(self):
        nonterminal = _observation(
            street="turn", call_amount=10.0, pot=100.0, stack=90.0,
            players=_players(button=0, active={0, 5}, stacks={0: 90.0, 5: 80.0}),
            current_bet=10.0,
        )
        self.assertFalse(_postflop_call_is_terminal(nonterminal))
        self.assertEqual(_postflop_call_min_equity(nonterminal, 0.5, 0.0), 0.25)

        # If the only live opponent is all-in, a turn call is terminal even
        # though hero has chips left; a third live bettor would make it
        # nonterminal again.
        all_in_players = _players(button=0, active={0, 5}, stacks={0: 90.0, 5: 0.0})
        all_in_players[5]["round_contribution"] = 10.0
        turn = dict(nonterminal, players=all_in_players)
        self.assertTrue(_postflop_call_is_terminal(turn))
        self.assertAlmostEqual(_postflop_call_min_equity(turn, 0.5, 0.0), 0.47)
        live_players = _players(button=0, active={0, 1, 5}, stacks={0: 90.0, 1: 80.0, 5: 0.0})
        live_players[1]["round_contribution"] = 10.0
        live_players[5]["round_contribution"] = 10.0
        self.assertFalse(_postflop_call_is_terminal(dict(turn, players=live_players)))

    def test_noise_call_floor_preserves_fold_and_all_in_probabilities(self):
        class ChoiceRecorder:
            def choice(self, choices):
                self.choices = list(choices)
                return self.choices[0]

        recorder = ChoiceRecorder()
        obs = _observation(call_amount=10.0, pot=100.0, can_raise=True)
        action = GenomePolicy._noise_action(obs, recorder, allow_call=False)
        self.assertEqual([choice["action"] for choice in recorder.choices],
                         ["fold", "fold", "all_in"])
        self.assertEqual(action["action"], "fold")

    def test_load_noise_keeps_existing_floor_for_nonterminal_postflop_calls(self):
        genes = dict(REFERENCE_GENES, agg_semibluff=0.0,
                     post_commit_spr=0.0, post_call_margin=0.0)
        players = _players(button=0, active={0, 5}, stacks={0: 90.0, 5: 80.0})
        obs = _observation(
            street="turn", players=players, call_amount=10.0, pot=100.0,
            stack=90.0, current_bet=10.0, active_opponents=1, can_raise=False,
        )
        self.assertFalse(_postflop_call_is_terminal(obs))

        class FirstChoiceRandom(random.Random):
            def random(self):
                return 0.0

            def choice(self, choices):
                return choices[0]

        with patch("evopoker.policy.postflop_equity", return_value=0.0):
            action = GenomePolicy(genes, load_noise=1.0).decide(
                dict(obs, rng=FirstChoiceRandom(145)))
        self.assertEqual(action["action"], "fold")

    def test_decide_does_not_reuse_prior_postflop_equity(self):
        policy = GenomePolicy(dict(REFERENCE_GENES))
        policy._last_postflop_call_equity = 1.0
        obs = _observation(call_amount=10.0, pot=1000.0, can_raise=False)
        with patch.object(GenomePolicy, "_postflop_action", return_value={"action": "call"}):
            action = policy.decide(obs)
        self.assertEqual(action["action"], "fold")

    def test_randomized_postflop_actions_never_offer_a_subfloor_call(self):
        class ScriptedRandom:
            def __init__(self):
                self.values = iter((0.0, 0.99))

            def random(self):
                return next(self.values)

        genes = dict(REFERENCE_GENES)
        genes["ada_mix_temperature"] = 1.0
        policy = GenomePolicy(genes)
        obs = _observation(call_amount=10.0, pot=1000.0)
        action = policy._softmax_mix({"action": "fold"}, obs,
                                     ScriptedRandom(), allow_call=False)
        self.assertNotEqual(action["action"], "call")
        action = policy._softmax_mix({"action": "call"}, obs,
                                     ScriptedRandom(), allow_call=False)
        self.assertNotEqual(action["action"], "call")

    def test_postflop_decision_tolerates_missing_player_list(self):
        genes = dict(REFERENCE_GENES)
        policy = GenomePolicy(genes)
        obs = _observation(call_amount=0.0, preflop_aggressor_id=None,
                           action_history=(), can_raise=False)
        obs.pop("players")
        with patch("evopoker.policy.postflop_equity", return_value=0.10):
            self.assertEqual(policy._postflop_action(obs, random.Random(4))["action"], "check")


if __name__ == "__main__":
    unittest.main()
