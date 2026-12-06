import json
import random
import unittest
from pathlib import Path

from evopoker.baselines import BASELINE_NAMES, REFERENCE_GENES, baseline_zoo
from evopoker.cards import parse_card
from evopoker.equity import (PREFLOP_CLASSES, _opponent_outcomes, draw_outs,
                             postflop_equity, preflop_class, preflop_rank,
                             preflop_strength)
from evopoker.policy import GenomePolicy, STRATEGY_GENES, _is_draw


class PolicyEquityTests(unittest.TestCase):
    def test_all_169_preflop_classes_and_rank_order(self):
        self.assertEqual(len(PREFLOP_CLASSES), 169)
        self.assertEqual(len({row[0] for row in PREFLOP_CLASSES}), 169)
        aa = (parse_card("As"), parse_card("Ah"))
        seven_two_off = (parse_card("7c"), parse_card("2d"))
        self.assertEqual(preflop_class(aa), "AA")
        self.assertGreater(preflop_strength(aa), preflop_strength(seven_two_off))
        self.assertGreater(postflop_equity(aa, []), 0.5)
        ranks = []
        for _label, high, low, suited, _score in PREFLOP_CLASSES:
            high_card, low_card = high - 2, low - 2
            if high == low:
                hole = (high_card, 13 + low_card)
            elif suited:
                hole = (high_card, low_card)
            else:
                hole = (high_card, 13 + low_card)
            ranks.append(preflop_rank(hole))
        self.assertEqual(sorted(ranks), list(range(1, 170)))

    def test_postflop_equity_uses_board_draws_ranges_and_multiway(self):
        hole = tuple(parse_card(x) for x in "Ah Kh".split())
        flop = tuple(parse_card(x) for x in "Qh 2c 7h".split())
        draw = postflop_equity(hole, flop, draw_respect=1.0)
        ignore = postflop_equity(hole, flop, draw_respect=0.0)
        multiway = postflop_equity(hole, flop, opponents=4, draw_respect=0.0)
        range_hole = tuple(parse_card(x) for x in "8c 3d".split())
        range_board = tuple(parse_card(x) for x in "Kc 7d 2h".split())
        random_range = postflop_equity(range_hole, range_board)
        tight_range = postflop_equity(range_hole, range_board, range_strength=1.0)
        self.assertEqual(draw, ignore)
        self.assertLess(tight_range, random_range)
        self.assertLess(multiway, ignore)

    def test_board_relative_equity_and_exact_river_regressions(self):
        def cards(text):
            return tuple(parse_card(card) for card in text.split())

        weak = cards("7c 2d")
        board_flush = cards("3h 5h 8h Jh Kh")
        board_straight = cards("9s Tc Jh Qd Kc")
        self.assertLess(postflop_equity(weak, board_flush), 0.60)
        self.assertLess(postflop_equity(weak, board_straight), 0.60)

        paired_board = cards("Ks Kh Qs Qh 3c")
        aces = postflop_equity(cards("As Ah"), paired_board)
        seven_deuce = postflop_equity(cards("7c 2d"), paired_board)
        self.assertGreater(aces, seven_deuce + 0.25)
        self.assertLess(postflop_equity(cards("2c 3d"), cards("Ks Kh 7s")), 0.40)

        river = cards("As Ad 7c 5h 2s")
        self.assertAlmostEqual(postflop_equity(cards("Kc Qd"), river), 0.4975, places=3)
        self.assertAlmostEqual(postflop_equity(cards("8c 3d"), river), 0.0389, places=3)
        royal_board = cards("As Ks Qs Js Ts")
        weak = cards("2c 3d")
        self.assertEqual(postflop_equity(weak, royal_board), 0.5)
        self.assertAlmostEqual(postflop_equity(weak, royal_board, opponents=5), 1 / 6)
        self.assertAlmostEqual(postflop_equity(weak, royal_board, opponents=5,
                                               range_strength=1.0), 1 / 6)

    def test_multiway_equity_is_monotone_and_tight_range_is_applied_once(self):
        cards = lambda text: tuple(parse_card(card) for card in text.split())
        hole = cards("8c 3d")
        river = cards("Kc 7d 2h 9s 4c")
        hands = (cards("As Ah"), cards("Qs Qd"), cards("9h Tc"))
        for hand in hands:
            equities = [postflop_equity(hand, river, opponents=count, draw_respect=0.0)
                        for count in range(1, 6)]
            self.assertTrue(all(left >= right for left, right in zip(equities, equities[1:])))
        range_weighted = _opponent_outcomes(hole, river, 1.0)
        expected = range_weighted[0] + 0.5 * range_weighted[1]
        self.assertAlmostEqual(postflop_equity(hole, river, range_strength=1.0), expected)

    def test_draw_detection_requires_hole_cards_to_contribute(self):
        cards = lambda text: tuple(parse_card(card) for card in text.split())
        self.assertFalse(_is_draw(cards("7c 2d"), cards("3h 5h 8h Jh")))
        self.assertFalse(_is_draw(cards("2c 3d"), cards("9s Tc Jh Qd")))
        self.assertTrue(_is_draw(cards("Ah Kh"), cards("Qh 2c 7h")))
        gutshot = cards("8c 3d")
        gutshot_board = cards("Qs Jh Td 2s")
        self.assertTrue(_is_draw(gutshot, gutshot_board))
        self.assertEqual({card % 13 for card in draw_outs(gutshot, gutshot_board)},
                         {parse_card("9c") % 13})

        pocket_pair = cards("6c 6d")
        straight_board = cards("7s 8h 9d Ks")
        outs = draw_outs(pocket_pair, straight_board)
        self.assertEqual(sum(card % 13 == parse_card("Tc") % 13 for card in outs), 4)
        self.assertTrue(_is_draw(pocket_pair, straight_board))

    def test_preflop_call_ranges_tighten_with_price_and_gene_endpoints(self):
        genes = dict(REFERENCE_GENES)
        genes.update(pf_call_vs_raise=1.0, pf_3bet_value=0.0,
                     pf_3bet_bluff=0.0, pf_4bet_jam=0.0, ada_mix_temperature=0.0)
        policy = GenomePolicy(genes)
        hole = (parse_card("9s"), parse_card("8d"))

        def facing(call_amount, pot, odds, position="BTN", strength_hole=hole,
                    raises=1, can_raise=False):
            history = [{"street": "preflop", "action": "raise"} for _ in range(raises)]
            return {"hole": strength_hole, "position": position, "call_amount": call_amount,
                    "current_bet": call_amount + 1, "pot": pot, "pot_odds": odds,
                    "stack": 100.0 - call_amount, "total_contribution": call_amount,
                    "action_history": history, "can_raise": can_raise,
                    "min_raise_to": 10.0, "opponent_stats": {}, "seat_id": "hero",
                    "players": [{"id": "villain", "in_hand": True}], "street": "preflop"}

        cheap = policy._preflop_action(facing(1, 10, 1 / 11), random.Random(7))
        expensive = policy._preflop_action(facing(50, 50, 0.5), random.Random(7))
        self.assertEqual(cheap["action"], "call")
        self.assertEqual(expensive["action"], "fold")

        aa = policy._preflop_action(facing(10, 40, 0.2, strength_hole=(parse_card("As"), parse_card("Ah")),
                                                raises=2, can_raise=True), random.Random(1))
        kk = policy._preflop_action(facing(10, 40, 0.2, strength_hole=(parse_card("Ks"), parse_card("Kh")),
                                                raises=2, can_raise=True), random.Random(1))
        self.assertEqual(aa["action"], "all_in")
        self.assertNotEqual(kk["action"], "all_in")

        # A short-stack branch must not bypass the zero endpoint of 4-bet/jam.
        short_kk = facing(8.0, 30.0, 0.2, strength_hole=(parse_card("Ks"), parse_card("Kh")),
                          raises=2, can_raise=True)
        short_kk.update(stack=2.0, total_contribution=8.0)
        self.assertNotEqual(policy._preflop_action(short_kk, random.Random(1))["action"], "all_in")

    def test_short_stack_genes_cover_ten_to_forty_bb(self):
        genes = dict(REFERENCE_GENES)
        genes.update(pf_open_late=1.0, pf_short_jam=1.0, pf_open_size=1.0,
                     ada_stack_depth=1.0, ada_mix_temperature=0.0)
        policy = GenomePolicy(genes)
        hole = (parse_card("8s"), parse_card("6s"))

        def open_at(stack_total):
            return {"hole": hole, "position": "BTN", "call_amount": 1.0,
                    "current_bet": 1.0, "pot": 2.5, "stack": stack_total - 1.0,
                    "total_contribution": 1.0, "action_history": [], "can_raise": True,
                    "min_raise_to": 2.0, "max_raise_to": stack_total + 0.5,
                    "opponent_stats": {}, "seat_id": "hero", "players": [],
                    "street": "preflop"}

        self.assertEqual(policy._preflop_action(open_at(10.0), random.Random(2))["action"], "all_in")
        self.assertEqual(policy._preflop_action(open_at(15.0), random.Random(2))["action"], "all_in")
        at_16 = policy._preflop_action(open_at(16.0), random.Random(2))
        at_25 = policy._preflop_action(open_at(25.0), random.Random(2))
        at_40 = policy._preflop_action(open_at(40.0), random.Random(2))
        self.assertEqual(at_16["action"], "raise")
        self.assertEqual(at_25["action"], "raise")
        self.assertEqual(at_40["action"], "raise")
        self.assertLess(at_25["raise_to"], at_40["raise_to"])

    def test_blind_limp_logic_and_zero_weight_opponent_model(self):
        genes = dict(REFERENCE_GENES)
        genes.update(pf_open_sb=0.0, pf_bb_defend=0.0, pf_3bet_value=0.5,
                     ada_model_weight=0.0, ada_mix_temperature=0.0)
        policy = GenomePolicy(genes)
        limp = [{"street": "preflop", "action": "call"}]
        base = {"hole": (parse_card("7c"), parse_card("6d")), "call_amount": 0.5,
                "current_bet": 1.0, "stack": 99.5, "total_contribution": 0.5,
                "position": "SB", "action_history": limp, "can_raise": True,
                "min_raise_to": 2.0, "opponent_stats": {}, "seat_id": "hero"}
        self.assertEqual(policy._preflop_action(base, random.Random(1))["action"], "fold")
        policy.phenotype["pf_bb_defend"] = 1.0
        self.assertEqual(policy._preflop_action(base, random.Random(1))["action"], "call")

        bb = dict(base, hole=(parse_card("As"), parse_card("Ah")), call_amount=0.0,
                  total_contribution=1.0, stack=99.0, position="BB")
        self.assertEqual(policy._preflop_action(bb, random.Random(1))["action"], "raise")

        # With model weight zero, opponent stats are ignored by the decision.
        post = {"hole": (parse_card("Ah"), parse_card("Kd")),
                "board": tuple(parse_card(x) for x in "2c 7d Jh".split()),
                "street": "flop", "call_amount": 2.0, "pot": 8.0,
                "active_opponents": 1, "position": "BTN", "seat_id": "hero",
                "players": [{"id": "hero", "in_hand": True, "stack": 98.0},
                            {"id": "nit", "in_hand": True, "stack": 100.0}],
                "action_history": [], "preflop_aggressor_id": None,
                "can_raise": False, "stack": 98.0, "total_contribution": 2.0,
                "current_bet": 2.0, "min_raise_to": 5.0, "max_raise_to": 100.0,
                "round_contribution": 2.0, "last_bet_size": 2.0, "min_raise_size": 2.0,
                "rng": random.Random(44)}
        no_stats = policy.decide(dict(post, opponent_stats={}))
        with_stats = policy.decide(dict(post, opponent_stats={"nit": {
            "hands": 30, "vpip": 0.1, "pfr": 0.1, "af": 0.5, "fold_to_bet": 0.8}}))
        self.assertEqual(no_stats, with_stats)
        dead_nit = dict(post, opponent_stats={"nit": {
            "hands": 30, "vpip": 0.1, "pfr": 0.1, "af": 0.5, "fold_to_bet": 0.8}},
            players=[{"id": "hero", "in_hand": True, "stack": 98.0},
                     {"id": "nit", "in_hand": False, "stack": 100.0}])
        self.assertFalse(policy._read_opponents(dead_nit)[1])

    def test_genome_policy_requires_exact_strategy_gene_set(self):
        self.assertEqual(set(REFERENCE_GENES), set(STRATEGY_GENES))
        GenomePolicy(dict(REFERENCE_GENES))
        with self.assertRaises(ValueError):
            GenomePolicy({key: value for key, value in REFERENCE_GENES.items() if key != "pf_open_early"})
        extra = dict(REFERENCE_GENES, neutral_a=0.5)
        with self.assertRaises(ValueError):
            GenomePolicy(extra)
        out_of_range = dict(REFERENCE_GENES, pf_open_early=1.1)
        with self.assertRaises(ValueError):
            GenomePolicy(out_of_range)

    def test_reference_vector_is_complete_and_baseline_zoo_is_named(self):
        data = json.loads(Path(__file__).parents[1].joinpath("reference_genes.json").read_text())
        self.assertEqual(set(data["phenotype"]), set(STRATEGY_GENES))
        self.assertEqual(set(baseline_zoo()), set(BASELINE_NAMES))


if __name__ == "__main__":
    unittest.main()
