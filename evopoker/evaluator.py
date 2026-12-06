"""Fast Hold'em hand evaluator.

The evaluator works directly from rank counts and per-suit rank masks instead
of enumerating 21 five-card subsets.  Returned tuples compare lexicographically;
larger values are stronger.  The first item is the category (0 high card .. 8
straight flush), followed by five padded tie-break ranks.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

CATEGORY_NAMES = (
    "high_card", "one_pair", "two_pair", "three_of_a_kind", "straight",
    "flush", "full_house", "four_of_a_kind", "straight_flush",
)


def _make_straight_high_table() -> tuple[int, ...]:
    """Return the best straight high card for every thirteen-rank mask."""
    table = [0] * (1 << 13)
    for mask in range(1 << 13):
        for high in range(14, 5, -1):
            pattern = 0x1F << (high - 6)
            if mask & pattern == pattern:
                table[mask] = high
                break
        else:
            if mask & 0x100F == 0x100F:
                table[mask] = 5
    return tuple(table)


def _make_top_five_table() -> tuple[tuple[int, ...], ...]:
    """Cache descending ranks represented by each thirteen-rank mask."""
    return tuple(
        tuple(rank for rank in range(14, 1, -1) if mask & (1 << (rank - 2)))[:5]
        for mask in range(1 << 13)
    )


_STRAIGHT_HIGH_BY_MASK = _make_straight_high_table()
_TOP_FIVE_RANKS_BY_MASK = _make_top_five_table()
_CARD_RANKS = tuple(card % 13 + 2 for card in range(52))
_CARD_SUITS = tuple(card // 13 for card in range(52))


def _straight_high(mask: int) -> int:
    # Ranks use bit 0=2 through bit 12=Ace.  A wheel is A-2-3-4-5.
    if 0 <= mask < len(_STRAIGHT_HIGH_BY_MASK):
        return _STRAIGHT_HIGH_BY_MASK[mask]
    # Retain the old private helper's behavior for unusual out-of-domain masks.
    for high in range(14, 5, -1):
        pattern = 0x1F << (high - 6)
        if mask & pattern == pattern:
            return high
    return 5 if mask & 0x100F == 0x100F else 0


def _pad(category: int, *ranks: int) -> tuple[int, int, int, int, int, int]:
    return (category, *ranks, *((0,) * (5 - len(ranks))))


def _rank_code(category: int, rank1: int = 0, rank2: int = 0, rank3: int = 0,
               rank4: int = 0, rank5: int = 0) -> int:
    """Pack a rank tuple into an integer with identical lexicographic order."""
    return (((((category * 15 + rank1) * 15 + rank2) * 15 + rank3) * 15 + rank4) * 15 + rank5)


def _rank_tuple_from_code(code: int) -> tuple[int, int, int, int, int, int]:
    rank5 = code % 15
    code //= 15
    rank4 = code % 15
    code //= 15
    rank3 = code % 15
    code //= 15
    rank2 = code % 15
    code //= 15
    rank1 = code % 15
    category = code // 15
    return category, rank1, rank2, rank3, rank4, rank5


def _evaluate_counts(rank_counts: list[int], suit_counts: list[int],
                     suit_masks: list[int], rank_mask: int) -> int:
    # Straight flush.
    for s in range(4):
        if suit_counts[s] >= 5:
            high = _straight_high(suit_masks[s])
            if high:
                return _rank_code(8, high)

    quads = 0
    trips_hi = 0
    trips_lo = 0
    pairs_hi = 0
    pairs_lo = 0
    for r in range(14, 1, -1):
        n = rank_counts[r]
        if n == 4:
            quads = r
        elif n >= 3:
            if not trips_hi:
                trips_hi = r
            elif not trips_lo:
                trips_lo = r
            if not pairs_hi:
                pairs_hi = r
        elif n == 2:
            if not pairs_hi:
                pairs_hi = r
            elif not pairs_lo:
                pairs_lo = r

    if quads:
        kicker = max(r for r in range(14, 1, -1) if r != quads and rank_counts[r])
        return _rank_code(7, quads, kicker)
    if trips_hi:
        house_pair = trips_lo
        if not house_pair:
            house_pair = pairs_hi if pairs_hi != trips_hi else pairs_lo
    else:
        house_pair = 0
    if trips_hi and house_pair:
        return _rank_code(6, trips_hi, house_pair)

    for s in range(4):
        if suit_counts[s] >= 5:
            ranks = [r for r in range(14, 1, -1) if suit_masks[s] & (1 << (r - 2))]
            return _rank_code(5, *ranks[:5])

    straight = _straight_high(rank_mask)
    if straight:
        return _rank_code(4, straight)
    if trips_hi:
        kickers = [r for r in range(14, 1, -1) if r != trips_hi and rank_counts[r]][:2]
        return _rank_code(3, trips_hi, *kickers)
    if pairs_hi and pairs_lo:
        kicker = max(r for r in range(14, 1, -1)
                     if r != pairs_hi and r != pairs_lo and rank_counts[r])
        return _rank_code(2, pairs_hi, pairs_lo, kicker)
    if pairs_hi:
        kickers = [r for r in range(14, 1, -1) if r != pairs_hi and rank_counts[r]][:3]
        return _rank_code(1, pairs_hi, *kickers)
    high_cards = [r for r in range(14, 1, -1) if rank_counts[r]][:5]
    return _rank_code(0, *high_cards)


def _evaluate_code(cards: Iterable[int]) -> int:
    """Return a compact order-preserving rank for 5, 6 or 7 distinct cards."""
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
        r = card % 13 + 2
        s = card // 13
        rank_counts[r] += 1
        suit_counts[s] += 1
        suit_masks[s] |= 1 << (r - 2)
        rank_mask |= 1 << (r - 2)
        count += 1
    if count < 5 or count > 7:
        raise ValueError("evaluate expects 5, 6 or 7 cards")
    return _evaluate_counts(rank_counts, suit_counts, suit_masks, rank_mask)


def evaluate(cards: Iterable[int]) -> tuple[int, int, int, int, int, int]:
    """Evaluate 5, 6 or 7 distinct cards.

    The result is directly orderable with ordinary tuple comparisons.  This
    function performs no allocation proportional to the number of 5-card
    subsets and is suitable for repeated showdown evaluation.
    """
    return _rank_tuple_from_code(_evaluate_code(cards))


@lru_cache(maxsize=8192)
def _board_state(board: tuple[int, ...]):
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
    rank_count_masks = [0, 0, 0, 0]
    for rank in range(2, 15):
        count = rank_counts[rank]
        if count:
            rank_count_masks[count - 1] |= 1 << (rank - 2)
    flush_candidates = tuple(suit for suit, count in enumerate(suit_counts) if count >= 3)
    return (tuple(rank_counts), tuple(suit_counts), tuple(suit_masks), rank_mask,
            seen, tuple(rank_count_masks), flush_candidates)


@lru_cache(maxsize=8192)
def _board_state_from_valid_cards(board: tuple[int, ...]):
    """Build a cached river state for an internally dealt five-card board.

    Callers must provide five distinct integer card ids in [0, 51]. This hot
    path skips the public input checks and updates rank-count masks as cards
    are added, avoiding a second scan across all thirteen ranks.
    """
    if len(board) != 5:
        raise ValueError("known-card board state requires five cards")
    rank_counts = [0] * 15
    suit_counts = [0] * 4
    suit_masks = [0] * 4
    rank_count_masks = [0, 0, 0, 0]
    rank_mask = 0
    seen = 0
    for card in board:
        rank = _CARD_RANKS[card]
        suit = _CARD_SUITS[card]
        card_bit = 1 << card
        rank_bit = 1 << (rank - 2)
        count = rank_counts[rank]
        if count:
            rank_count_masks[count - 1] &= ~rank_bit
        rank_count_masks[count] |= rank_bit
        rank_counts[rank] = count + 1
        suit_counts[suit] += 1
        suit_masks[suit] |= rank_bit
        rank_mask |= rank_bit
        seen |= card_bit
    flush_candidates = tuple(suit for suit, count in enumerate(suit_counts) if count >= 3)
    return (tuple(rank_counts), tuple(suit_counts), tuple(suit_masks), rank_mask,
            seen, tuple(rank_count_masks), flush_candidates)


def _evaluate_hole_rank_suit_from_board_state(rank_a: int, suit_a: int,
                                               rank_b: int, suit_b: int, state,
                                               minimum_category: int | None = None):
    (_base_ranks, base_suits, base_suit_masks, base_rank_mask, _seen,
     base_count_masks, flush_candidates) = state
    bit_a = 1 << (rank_a - 2)
    bit_b = 1 << (rank_b - 2)
    hole_rank_mask = bit_a | bit_b
    rank_mask = base_rank_mask | hole_rank_mask

    # Only suits already holding at least three board cards can reach a flush
    # with these two hole cards. Check those directly before group ranking.
    for suit in flush_candidates:
        if suit_a == suit_b:
            reaches_flush = suit == suit_a and base_suits[suit] >= 3
        else:
            reaches_flush = (suit == suit_a or suit == suit_b) and base_suits[suit] >= 4
        if base_suits[suit] >= 5 or reaches_flush:
            suit_mask = base_suit_masks[suit]
            if suit == suit_a:
                suit_mask |= bit_a
            if suit == suit_b:
                suit_mask |= bit_b
            high = _straight_high(suit_mask)
            if high:
                if minimum_category is not None and minimum_category != 8:
                    return _rank_code(8)
                return _rank_code(8, high)

    base_one, base_two, base_three, base_four = base_count_masks
    if rank_a == rank_b:
        quads_mask = base_four | (base_two & hole_rank_mask)
        trips_mask = (base_three & ~hole_rank_mask) | (base_one & hole_rank_mask)
        pairs_mask = (base_two & ~hole_rank_mask)
        if not base_rank_mask & hole_rank_mask:
            pairs_mask |= hole_rank_mask
    else:
        quads_mask = base_four | (base_three & hole_rank_mask)
        trips_mask = (base_three & ~hole_rank_mask) | (base_two & hole_rank_mask)
        pairs_mask = (base_two & ~hole_rank_mask) | (base_one & hole_rank_mask)

    if quads_mask:
        if minimum_category is not None and minimum_category != 7:
            return _rank_code(7)
        quads = _TOP_FIVE_RANKS_BY_MASK[quads_mask][0]
        kicker = _TOP_FIVE_RANKS_BY_MASK[rank_mask & ~(1 << (quads - 2))][0]
        return _rank_code(7, quads, kicker)
    trip_ranks = _TOP_FIVE_RANKS_BY_MASK[trips_mask]
    pair_ranks = _TOP_FIVE_RANKS_BY_MASK[pairs_mask]
    if trip_ranks:
        if len(trip_ranks) > 1 or pair_ranks:
            if minimum_category is not None and minimum_category != 6:
                return _rank_code(6)
        if len(trip_ranks) > 1:
            return _rank_code(6, trip_ranks[0], trip_ranks[1])
        if pair_ranks:
            return _rank_code(6, trip_ranks[0], pair_ranks[0])
    for suit in flush_candidates:
        suit_count = base_suits[suit] + (suit == suit_a) + (suit == suit_b)
        if suit_count >= 5:
            if minimum_category is not None and minimum_category != 5:
                return _rank_code(5)
            suit_mask = base_suit_masks[suit]
            if suit == suit_a:
                suit_mask |= bit_a
            if suit == suit_b:
                suit_mask |= bit_b
            return _rank_code(5, *_TOP_FIVE_RANKS_BY_MASK[suit_mask])

    straight = _straight_high(rank_mask)
    if straight:
        if minimum_category is not None and minimum_category != 4:
            return _rank_code(4)
        return _rank_code(4, straight)
    if trip_ranks:
        if minimum_category is not None and minimum_category != 3:
            return _rank_code(3)
        kickers = _TOP_FIVE_RANKS_BY_MASK[rank_mask & ~(1 << (trip_ranks[0] - 2))]
        return _rank_code(3, trip_ranks[0], *kickers[:2])
    if len(pair_ranks) > 1:
        if minimum_category is not None and minimum_category != 2:
            return _rank_code(2)
        hi_pair, lo_pair = pair_ranks[:2]
        kicker = _TOP_FIVE_RANKS_BY_MASK[
            rank_mask & ~(1 << (hi_pair - 2)) & ~(1 << (lo_pair - 2))
        ][0]
        return _rank_code(2, hi_pair, lo_pair, kicker)
    if pair_ranks:
        if minimum_category is not None and minimum_category != 1:
            return _rank_code(1)
        kickers = _TOP_FIVE_RANKS_BY_MASK[rank_mask & ~(1 << (pair_ranks[0] - 2))]
        return _rank_code(1, pair_ranks[0], *kickers[:3])
    if minimum_category is not None and minimum_category != 0:
        return _rank_code(0)
    return _rank_code(0, *_TOP_FIVE_RANKS_BY_MASK[rank_mask])


def _evaluate_hole_cards_from_board_state(card_a: int, card_b: int, state):
    """Evaluate two known-legal cards against a cached board state."""
    return _evaluate_hole_rank_suit_from_board_state(
        _CARD_RANKS[card_a], _CARD_SUITS[card_a],
        _CARD_RANKS[card_b], _CARD_SUITS[card_b], state,
    )


def _evaluate_hole_from_board_state(hole: tuple[int, int], state):
    (_base_ranks, _base_suits, _base_suit_masks, _base_rank_mask, seen,
     _base_count_masks, _flush_candidates) = state
    if len(hole) != 2:
        raise ValueError("hole must contain exactly 2 cards")
    card_a, card_b = hole
    if not isinstance(card_a, int) or not 0 <= card_a < 52:
        raise ValueError(f"card must be an integer in [0, 51], got {card_a!r}")
    bit_a = 1 << card_a
    if seen & bit_a:
        raise ValueError("duplicate card")
    if not isinstance(card_b, int) or not 0 <= card_b < 52:
        raise ValueError(f"card must be an integer in [0, 51], got {card_b!r}")
    if seen & (1 << card_b) or card_a == card_b:
        raise ValueError("duplicate card")
    return _rank_tuple_from_code(_evaluate_hole_cards_from_board_state(card_a, card_b, state))


def evaluate_hole_on_board(hole: Iterable[int], board: Iterable[int]) -> tuple[int, int, int, int, int, int]:
    """Evaluate a two-card hand against a fixed 3, 4 or 5-card board."""
    hole_t = tuple(hole)
    if len(hole_t) != 2:
        raise ValueError("hole must contain exactly 2 cards")
    board_t = tuple(board)
    return _evaluate_hole_from_board_state(hole_t, _board_state(board_t))


def evaluate_5(cards: Iterable[int]) -> tuple[int, int, int, int, int, int]:
    cards = tuple(cards)
    if len(cards) != 5:
        raise ValueError("evaluate_5 expects exactly five cards")
    return evaluate(cards)


def evaluate_best(cards: Iterable[int]) -> tuple[int, int, int, int, int, int]:
    """Alias for :func:`evaluate`, retained for readable showdown call sites."""
    return evaluate(cards)


def category_name(value: tuple[int, ...]) -> str:
    return CATEGORY_NAMES[value[0]]
