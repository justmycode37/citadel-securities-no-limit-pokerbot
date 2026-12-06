import itertools
import random
import unittest
from collections import Counter

from evopoker.cards import FULL_DECK, parse_card
from evopoker.evaluator import evaluate, evaluate_5, evaluate_hole_on_board


def brute_five(cards):
    ranks = sorted((card % 13 + 2 for card in cards), reverse=True)
    counts = Counter(ranks)
    groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)
    flush = len({card // 13 for card in cards}) == 1
    unique = set(ranks)
    straight_high = 0
    if len(unique) == 5:
        if unique == {14, 2, 3, 4, 5}:
            straight_high = 5
        elif max(unique) - min(unique) == 4:
            straight_high = max(unique)
    if flush and straight_high:
        return (8, straight_high, 0, 0, 0, 0)
    if groups[0][0] == 4:
        quad = groups[0][1]
        kicker = next(rank for rank in ranks if rank != quad)
        return (7, quad, kicker, 0, 0, 0)
    if groups[0][0] == 3 and groups[1][0] == 2:
        return (6, groups[0][1], groups[1][1], 0, 0, 0)
    if flush:
        return (5, *ranks)
    if straight_high:
        return (4, straight_high, 0, 0, 0, 0)
    if groups[0][0] == 3:
        kickers = [r for r in ranks if r != groups[0][1]]
        return (3, groups[0][1], *kickers, 0, 0)
    pairs = sorted((rank for rank, count in counts.items() if count == 2), reverse=True)
    if len(pairs) == 2:
        kicker = next(r for r in ranks if r not in pairs)
        return (2, pairs[0], pairs[1], kicker, 0, 0)
    if len(pairs) == 1:
        kickers = [r for r in ranks if r != pairs[0]]
        return (1, pairs[0], *kickers, 0)
    return (0, *ranks)


class EvaluatorTests(unittest.TestCase):
    def test_known_hands(self):
        self.assertEqual(evaluate_5([parse_card(x) for x in "As 2d 3c 4h 5s".split()])[0], 4)
        self.assertEqual(evaluate([parse_card(x) for x in "As Ks Qs Js Ts 2d 3c".split()])[0], 8)
        self.assertEqual(evaluate([parse_card(x) for x in "Ah Ad Ac Kc Kd 2s 3h".split()])[0], 6)
        self.assertEqual(evaluate([parse_card(x) for x in "Ah Ad Ac As Kc 2s 3h".split()])[0], 7)

    def test_seven_card_result_matches_brute_five_card_maximum(self):
        rng = random.Random(7291)
        for _ in range(300):
            seven = rng.sample(FULL_DECK, 7)
            expected = max(brute_five(five) for five in itertools.combinations(seven, 5))
            self.assertEqual(evaluate(seven), expected)

    def test_fixed_board_evaluator_matches_general_evaluator(self):
        rng = random.Random(9917)
        for board_size in (3, 4, 5):
            for _ in range(100):
                cards = rng.sample(FULL_DECK, board_size + 2)
                board, hole = cards[:board_size], cards[board_size:]
                self.assertEqual(evaluate_hole_on_board(hole, board), evaluate(hole + board))

    def test_known_five_card_category_counts(self):
        expected = {
            0: 1_302_540, 1: 1_098_240, 2: 123_552, 3: 54_912,
            4: 10_200, 5: 5_108, 6: 3_744, 7: 624, 8: 40,
        }
        found = Counter()
        for hand in itertools.combinations(FULL_DECK, 5):
            found[evaluate_5(hand)[0]] += 1
        self.assertEqual(dict(found), expected)
        self.assertEqual(sum(found.values()), 2_598_960)

    def test_duplicate_and_wrong_card_counts_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([0, 0, 1, 2, 3])
        with self.assertRaises(ValueError):
            evaluate([0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
