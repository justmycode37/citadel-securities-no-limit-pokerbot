import random
import unittest
from unittest.mock import patch

from evopoker.unseen import UnseenPolicy


def _observation(**overrides):
    observation = {
        "street": "preflop",
        "position": "BTN",
        "hole": (11, 24),
        "board": (),
        "active_opponents": 5,
        "call_amount": 0.0,
        "pot": 3.0,
        "stack": 100.0,
        "stack_start": 100.0,
        "round_contribution": 1.0,
        "current_bet": 2.0,
        "min_raise_to": 4.0,
        "max_raise_to": 101.0,
        "min_raise_size": 2.0,
        "can_raise": True,
        "action_history": (),
        "rng": random.Random(1),
    }
    observation.update(overrides)
    return observation


class UnseenPolicyTests(unittest.TestCase):
    def test_raise_target_is_based_on_current_bet_when_facing_a_bet(self):
        obs = _observation(
            round_contribution=0.0,
            current_bet=10.0,
            min_raise_to=20.0,
            max_raise_to=100.0,
            min_raise_size=10.0,
            pot=20.0,
            call_amount=10.0,
        )

        action = UnseenPolicy._raise(obs, size_fraction=0.5)

        # Increment is max(10, (20 + 10) * .5) = 15, added to the
        # existing table bet of 10 for a raise-to of 25.
        self.assertEqual(action, {"action": "raise", "raise_to": 25.0})

    def test_raise_target_respects_the_legal_maximum(self):
        obs = _observation(
            current_bet=10.0,
            min_raise_to=20.0,
            max_raise_to=45.0,
            min_raise_size=10.0,
            pot=1000.0,
            call_amount=10.0,
        )

        action = UnseenPolicy._raise(obs, size_fraction=0.55)

        self.assertEqual(action, {"action": "raise", "raise_to": 45.0})

    def test_position_weighted_pressure_tightens_as_price_and_stack_risk_grow(self):
        policy = UnseenPolicy("position-weighted-pressure", seed=7)
        policy._pressure_frequency = 0.0
        low_price = _observation(
            pot=20.0,
            call_amount=2.0,
            stack=100.0,
            current_bet=4.0,
            action_history=({"street": "preflop", "action": "raise"},),
        )
        high_price = _observation(
            pot=30.0,
            call_amount=30.0,
            stack=30.0,
            current_bet=30.0,
            action_history=({"street": "preflop", "action": "raise"},),
        )

        # Keep hand strength fixed so only price and stack-at-risk differ.
        with patch("evopoker.unseen.preflop_strength", return_value=0.70):
            low_price_action = policy.decide(low_price)
            high_price_action = policy.decide(high_price)

        self.assertEqual(low_price_action, {"action": "call"})
        self.assertEqual(high_price_action, {"action": "fold"})

    def test_multiway_fit_or_fold_raises_first_in_but_calls_after_limp_or_raise(self):
        policy = UnseenPolicy("multiway-fit-or-fold", seed=7)
        unopened = _observation(call_amount=2.0)
        after_limp = _observation(
            call_amount=2.0,
            action_history=({"street": "preflop", "action": "call"},),
        )
        after_raise = _observation(
            call_amount=2.0,
            action_history=({"street": "preflop", "action": "raise"},),
        )

        with patch("evopoker.unseen.preflop_strength", return_value=0.80):
            unopened_action = policy.decide(unopened)
            after_limp_action = policy.decide(after_limp)
            after_raise_action = policy.decide(after_raise)

        self.assertEqual(unopened_action["action"], "raise")
        self.assertEqual(after_limp_action, {"action": "call"})
        self.assertEqual(after_raise_action, {"action": "call"})

    def test_decide_requires_engine_action_rng(self):
        policy = UnseenPolicy("position-weighted-pressure", seed=7)
        obs = _observation()
        del obs["rng"]

        with self.assertRaises(KeyError):
            policy.decide(obs)

    def test_decide_rejects_non_random_action_rng(self):
        policy = UnseenPolicy("position-weighted-pressure", seed=7)

        with self.assertRaisesRegex(TypeError, r"obs\['rng'\]"):
            policy.decide(_observation(rng=None))


if __name__ == "__main__":
    unittest.main()
