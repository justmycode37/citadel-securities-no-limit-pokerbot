import random
import unittest

from evopoker.baselines import BASELINE_NAMES, REFERENCE_GENES, baseline_zoo, make_baseline
from evopoker.cards import parse_card


def _cards(text):
    return tuple(parse_card(card) for card in text.split())


def _limped_observation(hole="As Ah", position="BTN"):
    return {
        "hole": _cards(hole), "position": position, "street": "preflop",
        "call_amount": 1.0 if position != "BB" else 0.0,
        "current_bet": 1.0, "pot": 3.5, "stack": 99.0,
        "total_contribution": 1.0 if position != "BB" else 2.0,
        "round_contribution": 0.0 if position != "BB" else 1.0,
        "min_raise_to": 2.0, "max_raise_to": 100.0, "can_raise": True,
        "action_history": ({"street": "preflop", "action": "call"},),
        "opponent_stats": {}, "seat_id": "hero", "rng": random.Random(3),
    }


class LimpPunisherTests(unittest.TestCase):
    def test_limp_punisher_isolates_top_quarter_late_and_tighter_early(self):
        bot = make_baseline("limp-punisher")
        late = bot.decide(_limped_observation("9s 8s", "BTN"))
        early = bot.decide(_limped_observation("9s 8s", "UTG"))
        premium = bot.decide(_limped_observation("As Ah", "UTG"))

        self.assertEqual(late["action"], "raise")
        self.assertEqual(late["raise_to"], 5.0)
        self.assertEqual(early["action"], "call")  # speculative overlimp, not an isolation
        self.assertEqual(premium["action"], "raise")
        self.assertEqual(premium["raise_to"], 5.0)

    def test_limp_punisher_uses_tag_for_other_situations(self):
        obs = _limped_observation(position="BTN")
        obs["action_history"] = ()
        tag = make_baseline("tag").decide(dict(obs, rng=random.Random(17)))
        punisher = make_baseline("limp-punisher").decide(dict(obs, rng=random.Random(17)))
        self.assertEqual(punisher, tag)

    def test_strong_limp_punisher_hand_calls_when_raising_is_unavailable(self):
        obs = _limped_observation("As Ah", "UTG")
        obs["can_raise"] = False
        action = make_baseline("limp-punisher").decide(obs)
        self.assertEqual(action["action"], "call")

    def test_rule_baselines_use_limp_isolation_sizing(self):
        obs = _limped_observation("As Ah", "BTN")
        for name in ("calling-station", "nit", "maniac", "lag", "pot-odds"):
            with self.subTest(name=name):
                action = make_baseline(name).decide(obs)
                self.assertEqual(action["action"], "raise")
                self.assertEqual(action["raise_to"], 5.0)

    def test_zoo_registration_and_reference_policy_remain_complete(self):
        self.assertIn("limp-punisher", BASELINE_NAMES)
        self.assertEqual(set(baseline_zoo()), set(BASELINE_NAMES))
        self.assertTrue(REFERENCE_GENES)


if __name__ == "__main__":
    unittest.main()
