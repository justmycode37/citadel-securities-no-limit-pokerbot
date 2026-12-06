import random
import unittest
from unittest.mock import patch

from evopoker.baselines import REFERENCE_GENES
from evopoker.cards import parse_card
from evopoker.policy import (GenomePolicy, _postflop_call_is_terminal,
                             _postflop_call_min_equity, _postflop_pot_odds)


def _cards(text):
    return tuple(parse_card(card) for card in text.split())


class RiverActionClosedTests(unittest.TestCase):
    def test_river_call_uses_nonterminal_price_when_player_is_still_to_act(self):
        labels = ["BTN", "SB", "BB", "UTG", "HJ", "CO"]
        positions = [None] * 6
        for offset, label in enumerate(labels):
            positions[offset] = label
        active = {2, 4, 5}
        contributions = [0.0, 20.0, 40.0, 0.0, 0.0, 40.0]
        players = [{
            "id": f"seat-{seat}", "position": positions[seat],
            "in_hand": seat in active, "all_in": False, "stack": 100.0,
            "contribution": contributions[seat],
            "round_contribution": 40.0 if seat == 2 else 0.0,
        } for seat in range(6)]
        obs = {
            "seat": 4, "seat_id": "seat-4", "position": "HJ", "street": "river",
            "hole": _cards("2c 2d"), "board": _cards("As Kh 9s 7d 3c"),
            "call_amount": 40.0, "pot": 100.0, "active_opponents": 2,
            "stack": 100.0, "total_contribution": 0.0,
            "round_contribution": 0.0, "current_bet": 40.0,
            "min_raise_to": 80.0, "max_raise_to": 100.0,
            "can_raise": False, "players": players, "action_history": (),
            "preflop_aggressor_id": None, "opponent_stats": {},
        }

        self.assertFalse(_postflop_call_is_terminal(obs))
        odds = _postflop_pot_odds(obs)
        self.assertAlmostEqual(odds, 40.0 / 140.0)
        self.assertAlmostEqual(_postflop_call_min_equity(obs, odds, 0.0), odds * 0.5)

        genes = dict(REFERENCE_GENES)
        genes.update(post_call_margin=0.0, post_commit_spr=0.0,
                     agg_fold_to_pressure=0.0, agg_float=0.0,
                     agg_semibluff=0.0, agg_check_raise=0.0)
        with patch("evopoker.policy.postflop_equity", return_value=0.20) as equity:
            action = GenomePolicy(genes)._postflop_action(obs, random.Random(19))

        self.assertEqual(action["action"], "call")
        self.assertEqual(equity.call_args.args[2], 2)

        # A bet can reopen action for players who already checked before the
        # bettor. They are before hero in the seat order but still owe a reply.
        wrapped_players = [dict(player) for player in players]
        live = {"seat-1", "seat-2", "seat-3", "seat-4"}
        wrapped_contributions = {"seat-0": 10.0, "seat-1": 20.0, "seat-2": 20.0,
                                 "seat-3": 40.0, "seat-4": 0.0, "seat-5": 10.0}
        for player in wrapped_players:
            player["in_hand"] = player["id"] in live
            player["contribution"] = wrapped_contributions[player["id"]]
            player["round_contribution"] = 40.0 if player["id"] == "seat-3" else 0.0
        wrapped = dict(obs, players=wrapped_players, active_opponents=3)
        self.assertFalse(_postflop_call_is_terminal(wrapped))

    def test_all_in_call_keeps_side_pot_out_of_hero_pot_odds(self):
        players = [
            {"id": "hero", "in_hand": True, "all_in": False, "stack": 5.0,
             "contribution": 5.0, "round_contribution": 5.0},
            {"id": "bettor", "in_hand": True, "all_in": False, "stack": 0.0,
             "contribution": 100.0, "round_contribution": 100.0},
            {"id": "caller", "in_hand": True, "all_in": False, "stack": 95.0,
             "contribution": 5.0, "round_contribution": 5.0},
        ]
        obs = {"street": "river", "seat_id": "hero", "stack": 5.0,
               "call_amount": 95.0, "pot": 110.0, "current_bet": 100.0,
               "players": players}

        self.assertTrue(_postflop_call_is_terminal(obs))
        # The pending caller adds 5 eligible chips if they fold and 10 if they
        # call. With no history, the neutral 50% prior prices their two cases
        # at an expected eligible pot of 27.5.
        self.assertAlmostEqual(_postflop_pot_odds(obs), 5.0 / 27.5)

    def test_nonriver_all_in_without_player_list_is_still_terminal(self):
        self.assertTrue(_postflop_call_is_terminal({
            "street": "turn", "stack": 5.0, "call_amount": 5.0,
        }))


if __name__ == "__main__":
    unittest.main()
