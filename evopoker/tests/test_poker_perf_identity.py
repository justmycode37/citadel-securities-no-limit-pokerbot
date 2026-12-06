"""Frozen pre-optimization behavior checks for the poker hot paths."""

from __future__ import annotations

import json
import random
import unittest
from functools import lru_cache
from pathlib import Path

from evopoker.arena import Climate, play_table
from evopoker.equity import _estimate_cached, postflop_equity
from evopoker.evaluator import evaluate, evaluate_hole_on_board


# Frozen from the original evaluator.py before optimization. Keep this copy
# independent of the implementation under test so future edits still compare
# against the original behavior.
def _reference_straight_high(mask: int) -> int:
    for high in range(14, 5, -1):
        if mask & (0x1F << (high - 6)) == (0x1F << (high - 6)):
            return high
    if mask & 0x100F == 0x100F:
        return 5
    return 0


def _reference_pad(category: int, *ranks: int) -> tuple[int, int, int, int, int, int]:
    return (category, *ranks, *((0,) * (5 - len(ranks))))


def _reference_evaluate_counts(rank_counts: list[int], suit_counts: list[int],
                               suit_masks: list[int], rank_mask: int
                               ) -> tuple[int, int, int, int, int, int]:
    for suit in range(4):
        if suit_counts[suit] >= 5:
            high = _reference_straight_high(suit_masks[suit])
            if high:
                return _reference_pad(8, high)
    quads = 0
    trips_hi = 0
    trips_lo = 0
    pairs_hi = 0
    pairs_lo = 0
    for rank in range(14, 1, -1):
        count = rank_counts[rank]
        if count == 4:
            quads = rank
        elif count >= 3:
            if not trips_hi:
                trips_hi = rank
            elif not trips_lo:
                trips_lo = rank
            if not pairs_hi:
                pairs_hi = rank
        elif count == 2:
            if not pairs_hi:
                pairs_hi = rank
            elif not pairs_lo:
                pairs_lo = rank
    if quads:
        kicker = max(rank for rank in range(14, 1, -1)
                     if rank != quads and rank_counts[rank])
        return _reference_pad(7, quads, kicker)
    if trips_hi:
        house_pair = trips_lo
        if not house_pair:
            house_pair = pairs_hi if pairs_hi != trips_hi else pairs_lo
    else:
        house_pair = 0
    if trips_hi and house_pair:
        return _reference_pad(6, trips_hi, house_pair)
    for suit in range(4):
        if suit_counts[suit] >= 5:
            ranks = [rank for rank in range(14, 1, -1)
                     if suit_masks[suit] & (1 << (rank - 2))]
            return _reference_pad(5, *ranks[:5])
    straight = _reference_straight_high(rank_mask)
    if straight:
        return _reference_pad(4, straight)
    if trips_hi:
        kickers = [rank for rank in range(14, 1, -1)
                   if rank != trips_hi and rank_counts[rank]][:2]
        return _reference_pad(3, trips_hi, *kickers)
    if pairs_hi and pairs_lo:
        kicker = max(rank for rank in range(14, 1, -1)
                     if rank != pairs_hi and rank != pairs_lo and rank_counts[rank])
        return _reference_pad(2, pairs_hi, pairs_lo, kicker)
    if pairs_hi:
        kickers = [rank for rank in range(14, 1, -1)
                   if rank != pairs_hi and rank_counts[rank]][:3]
        return _reference_pad(1, pairs_hi, *kickers)
    high_cards = [rank for rank in range(14, 1, -1) if rank_counts[rank]][:5]
    return _reference_pad(0, *high_cards)


def _reference_evaluate(cards) -> tuple[int, int, int, int, int, int]:
    rank_counts = [0] * 15
    suit_counts = [0] * 4
    suit_masks = [0] * 4
    rank_mask = 0
    count = 0
    seen = 0
    for card in cards:
        if not isinstance(card, int) or not 0 <= card < 52:
            raise ValueError(f"card must be an integer in [0, 51], got {card!r}")
        bit = 1 << card
        if seen & bit:
            raise ValueError("duplicate card")
        seen |= bit
        rank = card % 13 + 2
        suit = card // 13
        rank_counts[rank] += 1
        suit_counts[suit] += 1
        suit_masks[suit] |= 1 << (rank - 2)
        rank_mask |= 1 << (rank - 2)
        count += 1
    if count < 5 or count > 7:
        raise ValueError("evaluate expects 5, 6 or 7 cards")
    return _reference_evaluate_counts(rank_counts, suit_counts, suit_masks, rank_mask)


@lru_cache(maxsize=64)
def _reference_board_state(board: tuple[int, ...]):
    if len(board) not in (3, 4, 5):
        raise ValueError("board must contain 3, 4 or 5 cards")
    rank_counts = [0] * 15
    suit_counts = [0] * 4
    suit_masks = [0] * 4
    rank_mask = 0
    seen = 0
    for card in board:
        if not isinstance(card, int) or not 0 <= card < 52:
            raise ValueError(f"card must be an integer in [0, 51], got {card!r}")
        bit = 1 << card
        if seen & bit:
            raise ValueError("duplicate card")
        seen |= bit
        rank = card % 13 + 2
        suit = card // 13
        rank_counts[rank] += 1
        suit_counts[suit] += 1
        suit_masks[suit] |= 1 << (rank - 2)
        rank_mask |= 1 << (rank - 2)
    return tuple(rank_counts), tuple(suit_counts), tuple(suit_masks), rank_mask, seen


def _reference_evaluate_hole_from_board_state(hole: tuple[int, int], state):
    base_ranks, base_suits, base_suit_masks, base_rank_mask, seen = state
    if len(hole) != 2:
        raise ValueError("hole must contain exactly 2 cards")
    rank_counts = list(base_ranks)
    suit_counts = list(base_suits)
    suit_masks = list(base_suit_masks)
    rank_mask = base_rank_mask
    for card in hole:
        if not isinstance(card, int) or not 0 <= card < 52:
            raise ValueError(f"card must be an integer in [0, 51], got {card!r}")
        bit = 1 << card
        if seen & bit:
            raise ValueError("duplicate card")
        seen |= bit
        rank = card % 13 + 2
        suit = card // 13
        rank_counts[rank] += 1
        suit_counts[suit] += 1
        suit_masks[suit] |= 1 << (rank - 2)
        rank_mask |= 1 << (rank - 2)
    return _reference_evaluate_counts(rank_counts, suit_counts, suit_masks, rank_mask)


def _reference_evaluate_hole_on_board(hole, board):
    hole_t = tuple(hole)
    if len(hole_t) != 2:
        raise ValueError("hole must contain exactly 2 cards")
    return _reference_evaluate_hole_from_board_state(hole_t, _reference_board_state(tuple(board)))


# Semantic play_table fixture for the complete-runout equity model (40 hands per seed).
_REFERENCE_PLAY_TABLE_JSON = r'''{"101":{"net_bb":[-44.219931381999956,49.989599999999996,102.07440000000003,63.35700000000003,-235.973068618,64.77200000000005],"hands":40,"stats":[{"vpip":0.35,"pfr":0.275,"af":2.4285714285714284,"wtsd":0.5,"wsd":0.5,"fold_to_bet":0.6041666666666666,"bb_won_showdown":56.94000000000001,"hands":40,"vpip_hands":14,"pfr_hands":11,"showdowns":2,"showdown_wins":1,"saw_flop":4,"bets":5,"raises":12,"calls":7,"folds_to_bet":29,"faced_bet":48,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.2,"pfr":0.175,"af":4.5,"wtsd":1.0,"wsd":1.0,"fold_to_bet":0.7804878048780488,"bb_won_showdown":89.61919999999999,"hands":40,"vpip_hands":8,"pfr_hands":7,"showdowns":2,"showdown_wins":2,"saw_flop":2,"bets":2,"raises":7,"calls":2,"folds_to_bet":32,"faced_bet":41,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.275,"pfr":0.225,"af":2.4285714285714284,"wtsd":0.8,"wsd":0.5,"fold_to_bet":0.6041666666666666,"bb_won_showdown":401.0,"hands":40,"vpip_hands":11,"pfr_hands":9,"showdowns":4,"showdown_wins":2,"saw_flop":5,"bets":5,"raises":12,"calls":7,"folds_to_bet":29,"faced_bet":48,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.3,"pfr":0.275,"af":4.25,"wtsd":0.75,"wsd":0.3333333333333333,"fold_to_bet":0.6590909090909091,"bb_won_showdown":201.50000000000003,"hands":40,"vpip_hands":12,"pfr_hands":11,"showdowns":3,"showdown_wins":1,"saw_flop":4,"bets":6,"raises":11,"calls":4,"folds_to_bet":29,"faced_bet":44,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.175,"pfr":0.15,"af":1.3333333333333333,"wtsd":0.6666666666666666,"wsd":0.0,"fold_to_bet":0.72,"bb_won_showdown":0.0,"hands":40,"vpip_hands":7,"pfr_hands":6,"showdowns":2,"showdown_wins":0,"saw_flop":3,"bets":0,"raises":8,"calls":6,"folds_to_bet":36,"faced_bet":50,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.125,"pfr":0.1,"af":3.5,"wtsd":0.5,"wsd":1.0,"fold_to_bet":0.8636363636363636,"bb_won_showdown":200.50000000000006,"hands":40,"vpip_hands":5,"pfr_hands":4,"showdowns":1,"showdown_wins":1,"saw_flop":2,"bets":3,"raises":4,"calls":2,"folds_to_bet":38,"faced_bet":44,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0}]},"17":{"net_bb":[71.59776,17.18929999999999,-242.73348000000001,59.21793999999997,107.38848,-12.659999999999997],"hands":40,"stats":[{"vpip":0.275,"pfr":0.275,"af":7.0,"wtsd":1.0,"wsd":0.5,"fold_to_bet":0.723404255319149,"bb_won_showdown":201.5,"hands":40,"vpip_hands":11,"pfr_hands":11,"showdowns":2,"showdown_wins":1,"saw_flop":2,"bets":3,"raises":11,"calls":2,"folds_to_bet":34,"faced_bet":47,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.275,"pfr":0.2,"af":2.75,"wtsd":0.0,"wsd":0.0,"fold_to_bet":0.717391304347826,"bb_won_showdown":0.0,"hands":40,"vpip_hands":11,"pfr_hands":8,"showdowns":0,"showdown_wins":0,"saw_flop":3,"bets":2,"raises":9,"calls":4,"folds_to_bet":33,"faced_bet":46,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.35,"pfr":0.25,"af":1.3636363636363635,"wtsd":0.75,"wsd":0.0,"fold_to_bet":0.54,"bb_won_showdown":0.0,"hands":40,"vpip_hands":14,"pfr_hands":10,"showdowns":3,"showdown_wins":0,"saw_flop":4,"bets":3,"raises":12,"calls":11,"folds_to_bet":27,"faced_bet":50,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.425,"pfr":0.4,"af":11.0,"wtsd":0.4,"wsd":1.0,"fold_to_bet":0.6,"bb_won_showdown":129.10248,"hands":40,"vpip_hands":17,"pfr_hands":16,"showdowns":2,"showdown_wins":2,"saw_flop":5,"bets":6,"raises":16,"calls":2,"folds_to_bet":27,"faced_bet":45,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.125,"pfr":0.125,"af":9.0,"wtsd":0.5,"wsd":1.0,"fold_to_bet":0.8181818181818182,"bb_won_showdown":200.5,"hands":40,"vpip_hands":5,"pfr_hands":5,"showdowns":1,"showdown_wins":1,"saw_flop":2,"bets":2,"raises":7,"calls":1,"folds_to_bet":36,"faced_bet":44,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.05,"pfr":0.05,"af":2.0,"wtsd":0.0,"wsd":0.0,"fold_to_bet":0.9512195121951219,"bb_won_showdown":0.0,"hands":40,"vpip_hands":2,"pfr_hands":2,"showdowns":0,"showdown_wins":0,"saw_flop":0,"bets":0,"raises":2,"calls":0,"folds_to_bet":39,"faced_bet":41,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0}]},"20261205":{"net_bb":[263.3368472000001,-119.70500000000001,-126.55299999999997,8.534652799999975,-15.613499999999974,-10.0],"hands":40,"stats":[{"vpip":0.325,"pfr":0.25,"af":1.4375,"wtsd":0.875,"wsd":0.7142857142857143,"fold_to_bet":0.5,"bb_won_showdown":924.9218144,"hands":40,"vpip_hands":13,"pfr_hands":10,"showdowns":7,"showdown_wins":5,"saw_flop":8,"bets":11,"raises":12,"calls":16,"folds_to_bet":28,"faced_bet":56,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.3,"pfr":0.275,"af":3.25,"wtsd":1.0,"wsd":0.0,"fold_to_bet":0.6382978723404256,"bb_won_showdown":0.0,"hands":40,"vpip_hands":12,"pfr_hands":11,"showdowns":2,"showdown_wins":0,"saw_flop":2,"bets":0,"raises":13,"calls":4,"folds_to_bet":30,"faced_bet":47,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.3,"pfr":0.25,"af":3.5,"wtsd":0.8333333333333334,"wsd":0.4,"fold_to_bet":0.5510204081632653,"bb_won_showdown":402.0,"hands":40,"vpip_hands":12,"pfr_hands":10,"showdowns":5,"showdown_wins":2,"saw_flop":6,"bets":5,"raises":16,"calls":6,"folds_to_bet":27,"faced_bet":49,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.35,"pfr":0.275,"af":2.5,"wtsd":0.6666666666666666,"wsd":0.5,"fold_to_bet":0.5686274509803921,"bb_won_showdown":287.14,"hands":40,"vpip_hands":14,"pfr_hands":11,"showdowns":4,"showdown_wins":2,"saw_flop":6,"bets":6,"raises":14,"calls":8,"folds_to_bet":29,"faced_bet":51,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.15,"pfr":0.1,"af":4.5,"wtsd":1.0,"wsd":0.5,"fold_to_bet":0.8181818181818182,"bb_won_showdown":201.50000000000003,"hands":40,"vpip_hands":6,"pfr_hands":4,"showdowns":2,"showdown_wins":1,"saw_flop":2,"bets":3,"raises":6,"calls":2,"folds_to_bet":36,"faced_bet":44,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.0,"pfr":0.0,"af":0.0,"wtsd":0.0,"wsd":0.0,"fold_to_bet":1.0,"bb_won_showdown":0.0,"hands":40,"vpip_hands":0,"pfr_hands":0,"showdowns":0,"showdown_wins":0,"saw_flop":0,"bets":0,"raises":0,"calls":0,"folds_to_bet":40,"faced_bet":40,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0}]},"43":{"net_bb":[126.56778940000002,276.707664,-231.4528,34.98600000000002,-110.4667894,-96.341864],"hands":40,"stats":[{"vpip":0.325,"pfr":0.3,"af":2.4285714285714284,"wtsd":0.75,"wsd":0.6666666666666666,"fold_to_bet":0.5833333333333334,"bb_won_showdown":401.5,"hands":40,"vpip_hands":13,"pfr_hands":12,"showdowns":3,"showdown_wins":2,"saw_flop":4,"bets":4,"raises":13,"calls":7,"folds_to_bet":28,"faced_bet":48,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.325,"pfr":0.275,"af":3.3333333333333335,"wtsd":0.5714285714285714,"wsd":0.75,"fold_to_bet":0.6530612244897959,"bb_won_showdown":612.4628,"hands":40,"vpip_hands":13,"pfr_hands":11,"showdowns":4,"showdown_wins":3,"saw_flop":7,"bets":9,"raises":11,"calls":6,"folds_to_bet":32,"faced_bet":49,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.225,"pfr":0.125,"af":0.8333333333333334,"wtsd":0.8333333333333334,"wsd":0.2,"fold_to_bet":0.660377358490566,"bb_won_showdown":200.49999999999997,"hands":40,"vpip_hands":9,"pfr_hands":5,"showdowns":5,"showdown_wins":1,"saw_flop":6,"bets":4,"raises":6,"calls":12,"folds_to_bet":35,"faced_bet":53,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.325,"pfr":0.275,"af":7.0,"wtsd":0.6,"wsd":0.6666666666666666,"fold_to_bet":0.6511627906976745,"bb_won_showdown":219.7,"hands":40,"vpip_hands":13,"pfr_hands":11,"showdowns":3,"showdown_wins":2,"saw_flop":5,"bets":9,"raises":12,"calls":3,"folds_to_bet":28,"faced_bet":43,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.175,"pfr":0.15,"af":1.4,"wtsd":0.5,"wsd":0.0,"fold_to_bet":0.75,"bb_won_showdown":0.0,"hands":40,"vpip_hands":7,"pfr_hands":6,"showdowns":1,"showdown_wins":0,"saw_flop":2,"bets":1,"raises":6,"calls":5,"folds_to_bet":33,"faced_bet":44,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.2,"pfr":0.125,"af":1.0,"wtsd":0.6666666666666666,"wsd":0.5,"fold_to_bet":0.7446808510638298,"bb_won_showdown":34.860671999999994,"hands":40,"vpip_hands":8,"pfr_hands":5,"showdowns":2,"showdown_wins":1,"saw_flop":3,"bets":2,"raises":5,"calls":7,"folds_to_bet":35,"faced_bet":47,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0}]},"997":{"net_bb":[92.31624000000001,194.308,30.65100000000001,-418.349,101.21476,-0.14100000000001955],"hands":40,"stats":[{"vpip":0.15,"pfr":0.075,"af":1.2,"wtsd":0.75,"wsd":0.3333333333333333,"fold_to_bet":0.7906976744186046,"bb_won_showdown":200.5,"hands":40,"vpip_hands":6,"pfr_hands":3,"showdowns":3,"showdown_wins":1,"saw_flop":4,"bets":2,"raises":4,"calls":5,"folds_to_bet":34,"faced_bet":43,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.375,"pfr":0.3,"af":2.625,"wtsd":0.6666666666666666,"wsd":0.75,"fold_to_bet":0.5686274509803921,"bb_won_showdown":601.5,"hands":40,"vpip_hands":15,"pfr_hands":12,"showdowns":4,"showdown_wins":3,"saw_flop":6,"bets":7,"raises":14,"calls":8,"folds_to_bet":29,"faced_bet":51,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.225,"pfr":0.225,"af":4.333333333333333,"wtsd":0.6,"wsd":0.6666666666666666,"fold_to_bet":0.7111111111111111,"bb_won_showdown":206.7,"hands":40,"vpip_hands":9,"pfr_hands":9,"showdowns":3,"showdown_wins":2,"saw_flop":5,"bets":3,"raises":10,"calls":3,"folds_to_bet":32,"faced_bet":45,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.375,"pfr":0.325,"af":2.0,"wtsd":0.6666666666666666,"wsd":0.0,"fold_to_bet":0.5094339622641509,"bb_won_showdown":0.0,"hands":40,"vpip_hands":15,"pfr_hands":13,"showdowns":4,"showdown_wins":0,"saw_flop":6,"bets":4,"raises":16,"calls":10,"folds_to_bet":27,"faced_bet":53,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.15,"pfr":0.125,"af":8.0,"wtsd":1.0,"wsd":1.0,"fold_to_bet":0.8571428571428571,"bb_won_showdown":214.36852,"hands":40,"vpip_hands":6,"pfr_hands":5,"showdowns":2,"showdown_wins":2,"saw_flop":2,"bets":3,"raises":5,"calls":1,"folds_to_bet":36,"faced_bet":42,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0},{"vpip":0.175,"pfr":0.15,"af":6.0,"wtsd":0.0,"wsd":0.0,"fold_to_bet":0.8292682926829268,"bb_won_showdown":0.0,"hands":40,"vpip_hands":7,"pfr_hands":6,"showdowns":0,"showdown_wins":0,"saw_flop":1,"bets":0,"raises":6,"calls":1,"folds_to_bet":34,"faced_bet":41,"open_limp":0.0,"overlimp":0.0,"open_limp_hands":0,"overlimp_hands":0}]}}'''
_REFERENCE_PLAY_TABLE = json.loads(_REFERENCE_PLAY_TABLE_JSON)


class PokerPerformanceIdentityTests(unittest.TestCase):
    def test_evaluator_matches_original_for_20000_random_hole_board_cases(self):
        rng = random.Random(0xE7010)
        for _ in range(20_000):
            cards = rng.sample(range(52), 7)
            board_size = rng.choice((3, 4, 5))
            hole = tuple(cards[:2])
            board = tuple(cards[2:2 + board_size])
            all_cards = hole + board
            with self.subTest(hole=hole, board=board):
                self.assertEqual(_reference_evaluate(all_cards), evaluate(all_cards))
                self.assertEqual(_reference_evaluate_hole_on_board(hole, board),
                                 evaluate_hole_on_board(hole, board))

    def test_equity_estimates_are_repeatable_and_bounded(self):
        rng = random.Random(0xE9017)
        boards = []
        for board_size in (3, 4, 5):
            for _ in range(2):
                boards.append(tuple(sorted(rng.sample(range(52), board_size))))
        for _ in range(24):
            board = boards[rng.randrange(len(boards))]
            available = [card for card in range(52) if card not in board]
            hole = tuple(sorted(rng.sample(available, 2)))
            opponents = rng.randint(1, 6)
            range_strength = rng.choice((0.0, 0.15, 0.4, 0.75, 1.0))
            draw_respect = rng.choice((0.0, 0.2, 0.5, 0.9, 1.0))
            _estimate_cached.cache_clear()
            actual = postflop_equity(hole, board, opponents, range_strength, draw_respect)
            _estimate_cached.cache_clear()
            repeated = postflop_equity(hole, board, opponents, range_strength, draw_respect)
            with self.subTest(hole=hole, board=board, opponents=opponents,
                              range_strength=range_strength, draw_respect=draw_respect):
                self.assertEqual(actual, repeated)
                self.assertGreaterEqual(actual, 0.0)
                self.assertLessEqual(actual, 1.0)

    def test_founder_play_table_matches_semantic_fixture_for_five_seeds(self):
        founder_dir = Path(__file__).resolve().parents[1] / "founders"
        seats = []
        for filename in ("neon.json", "opus.json", "sol.json"):
            payload = json.loads((founder_dir / filename).read_text(encoding="utf-8"))
            for founder in payload["founders"][:2]:
                seats.append({"kind": "genome", "id": founder["name"],
                              "phenotype": founder["genes"]})
        self.assertEqual(len(seats), 6)
        climate = Climate(stack_bb=100.0, ante_bb=0.0, table_size=6)
        for seed, expected in _REFERENCE_PLAY_TABLE.items():
            result = play_table(seats, 40, climate, int(seed))
            actual = {"net_bb": result.net_bb, "hands": result.hands, "stats": result.stats}
            with self.subTest(seed=seed):
                self._assert_close(expected, actual)

    def _assert_close(self, expected, actual, path="result"):
        # Decisions must match exactly; chip sums may differ in the last ulp across platforms/libm.
        if isinstance(expected, dict):
            self.assertEqual(set(expected), set(actual), path)
            for key in expected:
                self._assert_close(expected[key], actual[key], f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(expected), len(actual), path)
            for index, (left, right) in enumerate(zip(expected, actual)):
                self._assert_close(left, right, f"{path}[{index}]")
        elif isinstance(expected, float) or isinstance(actual, float):
            self.assertAlmostEqual(expected, actual, delta=1e-9 * max(1.0, abs(expected)), msg=path)
        else:
            self.assertEqual(expected, actual, path)


if __name__ == "__main__":
    unittest.main()
