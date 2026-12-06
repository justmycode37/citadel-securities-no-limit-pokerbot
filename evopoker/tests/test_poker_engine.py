import unittest
import random

from evopoker.arena import Climate, play_table
from evopoker.baselines import REFERENCE_GENES
from evopoker.cards import parse_card
from evopoker.engine import _pot_awards, play_hand


class CheckCallPolicy:
    def __init__(self):
        self.observations = []
        self.guessed_deck = None

    def decide(self, observation):
        self.observations.append(observation)
        if self.guessed_deck is None:
            clone = random.Random()
            clone.setstate(observation["rng"].getstate())
            self.guessed_deck = list(range(52))
            clone.shuffle(self.guessed_deck)
        return {"action": "call" if observation["call_amount"] > 0 else "check"}


class ShortJamPolicy:
    def __init__(self, seat):
        self.seat = seat
        self.observations = []

    def decide(self, obs):
        self.observations.append(obs)
        if self.seat == 0:
            if len(self.observations) == 1:
                return {"action": "raise", "raise_to": 60}
            # This requested re-raise must be downgraded after a short jam.
            return {"action": "raise", "raise_to": 150}
        if self.seat == 1:
            return {"action": "call"}
        return {"action": "all_in"}


class ReRaiseStatsPolicy:
    def __init__(self, seat):
        self.seat = seat
        self.observations = []

    def decide(self, obs):
        self.observations.append(obs)
        if self.seat == 0 and obs["current_bet"] < 10:
            return {"action": "raise", "raise_to": 3}
        if self.seat == 1 and obs["current_bet"] < 10:
            return {"action": "raise", "raise_to": 10}
        if self.seat == 2:
            return {"action": "fold"}
        return {"action": "call"}


class EngineTests(unittest.TestCase):
    def test_side_pot_split_and_folded_dead_money(self):
        board = tuple(parse_card(x) for x in "Ah Kh Qh Jh Th".split())
        holes = [tuple(parse_card(x) for x in row.split()) for row in ("2c 3c", "2d 3d", "2h 3h")]
        awards = _pot_awards([100.0, 50.0, 100.0], [True, True, False], holes, list(board))
        self.assertEqual(awards, [175.0, 75.0, 0.0])

    def test_observations_do_not_contain_opponent_hole_cards(self):
        left, right = CheckCallPolicy(), CheckCallPolicy()
        net, stats, details = play_hand([left, right], ["left", "right"], stack_bb=10,
                                        seed=192, details=True)
        self.assertAlmostEqual(sum(net), 0.0, places=7)
        self.assertEqual(len(stats), 2)
        self.assertNotEqual(details["holes"][0],
                            (left.guessed_deck[0], left.guessed_deck[2]))
        for policy in (left, right):
            for observation in policy.observations:
                self.assertEqual(len(observation["hole"]), 2)
                self.assertTrue(all("hole" not in player and "cards" not in player
                                    for player in observation["players"]))

    def test_chip_conservation_table_sizes_2_through_9(self):
        for size in range(2, 10):
            seats = [{"kind": "baseline", "id": f"r{i}", "name": "random-legal"}
                     for i in range(size)]
            result = play_table(seats, 12, Climate(stack_bb=20, ante_bb=0.25, table_size=size), 77)
            self.assertEqual(result.hands, 12)
            self.assertAlmostEqual(sum(result.net_bb), 0.0, places=6)
            self.assertTrue(all(row["hands"] == 12 for row in result.stats))

    def test_genome_table_repeats_exactly_from_same_seed(self):
        seats = [{"kind": "genome", "id": f"g{i}", "phenotype": dict(REFERENCE_GENES)}
                 for i in range(3)]
        climate = Climate(stack_bb=30, ante_bb=0.0, table_size=3)
        a = play_table(seats, 15, climate, 991)
        b = play_table(seats, 15, climate, 991)
        self.assertEqual(a.net_bb, b.net_bb)
        self.assertEqual(a.stats, b.stats)

    def test_climate_validates_table_size(self):
        with self.assertRaises(ValueError):
            Climate(table_size=10)

    def test_short_all_in_requeues_earlier_players_without_reopening_raise(self):
        policies = [ShortJamPolicy(0), ShortJamPolicy(1), ShortJamPolicy(2)]
        _net, _stats, details = play_hand(policies, ["a", "b", "c"], stack_bb=100,
                                          button=0, seed=21, details=True)
        actions_a = [row for row in details["actions"] if row["seat_id"] == "a"]
        actions_b = [row for row in details["actions"] if row["seat_id"] == "b"]
        self.assertEqual([row["action"] for row in actions_a], ["raise", "call"])
        self.assertEqual([row["action"] for row in actions_b], ["call", "call"])
        self.assertFalse(policies[0].observations[-1]["can_raise"])
        self.assertEqual(actions_a[-1]["current_bet"], 100)

    def test_heads_up_short_jam_reopens_call_decision(self):
        class HeadsUp:
            def __init__(self, seat):
                self.seat = seat
                self.observations = []

            def decide(self, obs):
                self.observations.append(obs)
                if self.seat == 0:
                    return {"action": "raise", "raise_to": 60} if len(self.observations) == 1 else {"action": "call"}
                return {"action": "all_in"}

        policies = [HeadsUp(0), HeadsUp(1)]
        _net, _stats, details = play_hand(policies, ["btn", "bb"], stack_bb=100,
                                          button=0, seed=22, details=True)
        self.assertEqual(len(policies[0].observations), 2)
        self.assertEqual([a["action"] for a in details["actions"] if a["seat_id"] == "btn"],
                         ["raise", "call"])

    def test_non_finite_raise_is_rejected_and_re_raise_counts_as_faced(self):
        class NonFinite:
            def __init__(self, seat):
                self.seat = seat
                self.acted = False
            def decide(self, obs):
                if self.seat == 0:
                    if not self.acted:
                        self.acted = True
                        return {"action": "raise", "raise_to": 3}
                    if obs["call_amount"] > 0:
                        return {"action": "raise", "raise_to": float("nan")}
                elif obs["call_amount"] > 0:
                    return {"action": "raise", "raise_to": 10}
                return {"action": "check"}

        _net, stats, details = play_hand([NonFinite(0), NonFinite(1)], ["a", "b"],
                                         stack_bb=20, button=0, seed=3, details=True)
        # BTN's invalid raise amount while facing the 3-bet is rejected as a
        # call, and the BB's raise decision is included in faced_bet.
        acts = [a["action"] for a in details["actions"] if a["seat_id"] == "a"]
        self.assertEqual(acts[:2], ["raise", "call"])
        self.assertEqual(stats[0]["faced_bet"], 2)
        self.assertEqual(stats[1]["faced_bet"], 1)
        self.assertEqual(stats[1]["folds_to_bet"], 0)

    def test_raise_while_facing_wager_counts_in_faced_bet_denominator(self):
        policies = [ReRaiseStatsPolicy(i) for i in range(3)]
        _net, stats = play_hand(policies, ["a", "b", "c"], stack_bb=20,
                                button=0, seed=13)
        # Seat b 3-bets while facing seat a's open; it must count as a wager-
        # facing decision even though it neither calls nor folds.
        self.assertEqual(stats[1]["faced_bet"], 1)
        self.assertEqual(stats[1]["fold_to_bet"], 0.0)


if __name__ == "__main__":
    unittest.main()
