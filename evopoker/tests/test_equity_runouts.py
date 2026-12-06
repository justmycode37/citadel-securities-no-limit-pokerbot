"""Accuracy checks for complete-deal showdown equity."""

from __future__ import annotations

import unittest
from itertools import combinations
from unittest.mock import patch

from evopoker.cards import parse_card
from evopoker.equity import (_draw_uniform_cards, _draw_weighted_opponent,
                             _range_weights, _sample_equity, postflop_equity,
                             preflop_class)
from evopoker.evaluator import (_CARD_RANKS, _CARD_SUITS, _board_state,
                                _evaluate_hole_cards_from_board_state,
                                _evaluate_hole_rank_suit_from_board_state)


def _cards(text: str) -> tuple[int, ...]:
    return tuple(sorted(parse_card(card) for card in text.split()))


def _exact_turn_equity(hole: tuple[int, int], board: tuple[int, ...]) -> float:
    """Enumerate every river and every legal heads-up hand on the turn."""
    unseen = [card for card in range(52) if card not in hole and card not in board]
    wins = ties = total = 0
    for river in unseen:
        state = _board_state(tuple(sorted(board + (river,))))
        hero_rank = _evaluate_hole_cards_from_board_state(hole[0], hole[1], state)
        for card_a, card_b in combinations((card for card in unseen if card != river), 2):
            opponent_rank = _evaluate_hole_cards_from_board_state(card_a, card_b, state)
            wins += hero_rank > opponent_rank
            ties += hero_rank == opponent_rank
            total += 1
    return (wins + ties / 2) / total


def _exact_weighted_turn_equity(hole: tuple[int, int], board: tuple[int, ...],
                                range_strength: float) -> float:
    """Enumerate weighted opponent hands first, then each legal river."""
    unseen = [card for card in range(52) if card not in hole and card not in board]
    range_weights = _range_weights(range_strength)
    weighted_share = total_weight = 0.0
    rivers_per_hand = len(unseen) - 2
    for card_a, card_b in combinations(unseen, 2):
        hand_weight = range_weights[preflop_class((card_a, card_b))]
        hand_share = 0.0
        for river in unseen:
            if river == card_a or river == card_b:
                continue
            state = _board_state(tuple(sorted(board + (river,))))
            hero_rank = _evaluate_hole_cards_from_board_state(hole[0], hole[1], state)
            opponent_rank = _evaluate_hole_cards_from_board_state(card_a, card_b, state)
            if hero_rank > opponent_rank:
                hand_share += 1.0
            elif hero_rank == opponent_rank:
                hand_share += 0.5
        weighted_share += hand_weight * hand_share / rivers_per_hand
        total_weight += hand_weight
    return weighted_share / total_weight


def _exact_flop_equity(hole: tuple[int, int], board: tuple[int, ...]) -> float:
    """Enumerate each unordered runout and every remaining opponent hand."""
    unseen = [card for card in range(52) if card not in hole and card not in board]
    wins = ties = total = 0
    for turn, river in combinations(unseen, 2):
        state = _board_state(tuple(sorted(board + (turn, river))))
        hero_rank = _evaluate_hole_cards_from_board_state(hole[0], hole[1], state)
        remaining = (card for card in unseen if card != turn and card != river)
        for card_a, card_b in combinations(remaining, 2):
            opponent_rank = _evaluate_hole_cards_from_board_state(card_a, card_b, state)
            wins += hero_rank > opponent_rank
            ties += hero_rank == opponent_rank
            total += 1
    return (wins + ties / 2) / total


class EquityRunoutTests(unittest.TestCase):
    def test_turn_samples_match_exact_heads_up_enumeration(self):
        spots = (
            ("5h 6d", "7s 8s 9s Ts", 0.450000),
            ("As Kd", "Qc Jh 2d 9s", None),
            ("Ah Kh", "Qh 2c 7h 3d", None),
            ("7c 7d", "7h 2s 4c 9d", None),
            ("9c 8c", "7c 6d 5h 4s", None),
            ("2c 3c", "As Ad Ks Qc", None),
        )
        for hole_text, board_text, expected in spots:
            hole, board = _cards(hole_text), _cards(board_text)
            exact = _exact_turn_equity(hole, board)
            if expected is not None:
                self.assertAlmostEqual(exact, expected, places=3)
            estimate, standard_error = _sample_equity(hole, board, 1, 0.0, None)
            public_estimate = postflop_equity(hole, board)
            with self.subTest(hole=hole_text, board=board_text):
                self.assertLessEqual(standard_error, 0.026)
                self.assertLessEqual(abs(estimate - exact), 3.0 * standard_error + 1e-12)
                self.assertEqual(public_estimate, estimate)
                self.assertLessEqual(abs(public_estimate - exact),
                                     3.0 * standard_error + 1e-12)

    def test_weighted_turn_samples_match_hand_dealt_first_enumeration(self):
        hole = _cards("As Kd")
        board = _cards("Qc Jh 2d 9s")
        exact = _exact_weighted_turn_equity(hole, board, range_strength=1.0)
        estimate, standard_error = _sample_equity(hole, board, 1, 1.0, None)
        self.assertLessEqual(abs(estimate - exact), 3.0 * standard_error + 1e-12)

    def test_weighted_deal_selects_disjoint_hands_before_runout(self):
        hole = _cards("As Kd")
        board = _cards("Qc Jh 2d 9s")
        unseen = {card for card in range(52) if card not in hole and card not in board}
        events = []

        def record_weighted(remaining, rng, acceptances):
            before = frozenset(remaining)
            hand = _draw_weighted_opponent(remaining, rng, acceptances)
            events.append(("opponent", before, frozenset(hand)))
            return hand

        def record_uniform(remaining, rng, count):
            before = frozenset(remaining)
            cards = _draw_uniform_cards(remaining, rng, count)
            events.append(("runout", before, frozenset(cards)))
            return cards

        with patch("evopoker.equity._draw_weighted_opponent", side_effect=record_weighted), \
                patch("evopoker.equity._draw_uniform_cards", side_effect=record_uniform):
            _sample_equity(hole, board, opponents=2, range_strength=1.0, samples=1)

        self.assertEqual([event[0] for event in events],
                         ["opponent", "opponent", "runout"])
        first_hand, second_hand, runout = events
        self.assertEqual(first_hand[1], frozenset(unseen))
        self.assertEqual(second_hand[1], frozenset(unseen - set(first_hand[2])))
        self.assertEqual(runout[1], frozenset(unseen - set(first_hand[2]) - set(second_hand[2])))
        self.assertTrue(first_hand[2].isdisjoint(second_hand[2]))
        self.assertTrue(runout[2].isdisjoint(first_hand[2] | second_hand[2]))

    def test_flop_samples_match_exact_heads_up_enumeration(self):
        hole = _cards("8c 3d")
        flop = _cards("Kc 7d 2h")
        exact = _exact_flop_equity(hole, flop)
        self.assertAlmostEqual(exact, 0.21110784066380736, places=12)
        estimate, estimate_se = _sample_equity(hole, flop, 1, 0.0, None)
        public_estimate = postflop_equity(hole, flop)
        self.assertLessEqual(estimate_se, 0.026)
        self.assertEqual(public_estimate, estimate)
        self.assertLessEqual(abs(public_estimate - exact), 3.0 * estimate_se)

    def test_shared_deck_multiway_equity_and_preflop_aces_reference(self):
        aces = _cards("As Ah")
        equities = [postflop_equity(aces, [], opponents=count)
                    for count in (1, 2, 5)]
        self.assertGreater(equities[0], equities[1])
        self.assertGreater(equities[1], equities[2])
        self.assertAlmostEqual(equities[2], 0.49, delta=0.02)

    def test_multiway_river_blockers_and_fractional_chop(self):
        hole = _cards("Ks Qh")
        river = _cards("2s 4s 7s Js 9d")
        opponents = 5
        exact = 1.0 - 2.0 * opponents / 45.0
        estimate, standard_error = _sample_equity(hole, river, opponents, 0.0, 20_000)
        self.assertLessEqual(abs(estimate - exact), 3.0 * standard_error)

        # A mixed-suit Broadway board is unbeatable, but avoids the royal-flush
        # shortcut and exercises fractional shares in sampled multiway deals.
        chop_hole = _cards("2c 3d")
        chop_board = _cards("As Kd Qh Jc Ts")
        self.assertEqual(postflop_equity(chop_hole, chop_board, opponents=3), 0.25)

    def test_flop_equity_is_monotone_as_opponents_are_added(self):
        hole = _cards("Kh 6d")
        flop = _cards("2h 3d 4h")
        equities = [postflop_equity(hole, flop, opponents=count)
                    for count in range(1, 7)]
        self.assertTrue(all(left >= right for left, right in zip(equities, equities[1:])))

    def test_opponent_limit_is_checked_before_royal_board_fast_path(self):
        hole = _cards("2c 3d")
        royal_board = _cards("As Ks Qs Js Ts")
        with self.assertRaisesRegex(ValueError, "too many opponents"):
            postflop_equity(hole, royal_board, opponents=23)

    def test_category_shortcuts_preserve_hand_ordering(self):
        hole = _cards("As Ah")
        board = _cards("Ks Qh Jc 7d 2s")
        state = _board_state(board)
        hero_rank = _evaluate_hole_cards_from_board_state(hole[0], hole[1], state)
        hero_category = hero_rank // 759_375
        available = [card for card in range(52) if card not in hole and card not in board]
        for card_a, card_b in combinations(available, 2):
            complete_rank = _evaluate_hole_cards_from_board_state(card_a, card_b, state)
            short_rank = _evaluate_hole_rank_suit_from_board_state(
                _CARD_RANKS[card_a], _CARD_SUITS[card_a],
                _CARD_RANKS[card_b], _CARD_SUITS[card_b], state, hero_category)
            self.assertEqual((short_rank > hero_rank, short_rank == hero_rank),
                             (complete_rank > hero_rank, complete_rank == hero_rank))

    def test_draw_respect_is_compatibility_only_after_runout_simulation(self):
        hole = _cards("Ah Kh")
        flop = _cards("Qh 2c 7h")
        self.assertEqual(postflop_equity(hole, flop, draw_respect=0.0),
                         postflop_equity(hole, flop, draw_respect=1.0))


if __name__ == "__main__":
    unittest.main()
