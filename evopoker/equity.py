"""Combination-weighted preflop ranks and deterministic showdown equity.

Incomplete boards use complete Monte Carlo deals: opponent hands are disjoint
and share the remaining deck with the board runout. Heads-up rivers enumerate
every legal holding exactly; multiway rivers are sampled from a shared deck.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from itertools import combinations

from .evaluator import (
    _CARD_RANKS,
    _CARD_SUITS,
    _board_state,
    _board_state_from_valid_cards,
    _evaluate_code,
    _evaluate_hole_cards_from_board_state,
    _evaluate_hole_rank_suit_from_board_state,
    _rank_code,
)


def _class_score(high: int, low: int, suited: bool) -> float:
    if high == low:
        return 100.0 + 5.0 * high
    gap = high - low - 1
    connector = 4.0 if gap == 0 else 2.0 if gap == 1 else 0.0
    return 40.0 + 4.5 * high + 2.5 * low + (9.0 if suited else 0.0) - 2.5 * gap + connector


def _make_preflop_classes() -> tuple[tuple[str, int, int, bool, float], ...]:
    rows = []
    for high in range(14, 1, -1):
        for low in range(high, 1, -1):
            if high == low:
                label = "".join("23456789TJQKA"[r - 2] for r in (high, low))
                rows.append((label, high, low, False, _class_score(high, low, False)))
            else:
                for suited in (True, False):
                    label = "".join("23456789TJQKA"[r - 2] for r in (high, low)) + ("s" if suited else "o")
                    rows.append((label, high, low, suited, _class_score(high, low, suited)))
    rows.sort(key=lambda item: (item[4], item[1], item[2], item[3]))
    return tuple(rows)


PREFLOP_CLASSES = _make_preflop_classes()
PREFLOP_CLASS_COUNT = len(PREFLOP_CLASSES)
_PREFLOP_ORDINAL = {row[0]: index + 1 for index, row in enumerate(PREFLOP_CLASSES)}
_CLASS_COMBOS = {row[0]: (6 if row[1] == row[2] else 4 if row[3] else 12)
                 for row in PREFLOP_CLASSES}
_PREFLOP_PERCENTILE: dict[str, float] = {}
_cumulative_combos = 0
for _row in PREFLOP_CLASSES:
    _count = _CLASS_COMBOS[_row[0]]
    _PREFLOP_PERCENTILE[_row[0]] = (_cumulative_combos + _count / 2) / 1326
    _cumulative_combos += _count
_PREFLOP_LABELS = tuple(sorted(_PREFLOP_PERCENTILE))


@lru_cache(maxsize=1326)
def _preflop_class_cards(a: int, b: int) -> str:
    ra, rb = a % 13 + 2, b % 13 + 2
    high, low = max(ra, rb), min(ra, rb)
    if high == low:
        return "".join("23456789TJQKA"[r - 2] for r in (high, low))
    suited = a // 13 == b // 13
    return "".join("23456789TJQKA"[r - 2] for r in (high, low)) + ("s" if suited else "o")


def _make_preflop_card_table() -> tuple[tuple[str, ...], ...]:
    labels = {(row[1], row[2], row[3]): row[0] for row in PREFLOP_CLASSES}
    rows = []
    for a in range(52):
        row = []
        for b in range(52):
            rank_a, rank_b = a % 13 + 2, b % 13 + 2
            high, low = max(rank_a, rank_b), min(rank_a, rank_b)
            suited = high != low and a // 13 == b // 13
            row.append(labels[(high, low, suited)])
        rows.append(tuple(row))
    return tuple(rows)


_PREFLOP_CLASS_BY_CARDS = _make_preflop_card_table()


def preflop_class(hole: tuple[int, int] | list[int]) -> str:
    if len(hole) != 2 or hole[0] == hole[1]:
        raise ValueError("preflop_class expects two distinct cards")
    a, b = hole
    if not 0 <= a < 52 or not 0 <= b < 52:
        raise ValueError("card outside [0, 51]")
    return _PREFLOP_CLASS_BY_CARDS[a][b]


def preflop_strength(hole: tuple[int, int] | list[int]) -> float:
    """Return the percentile rank of the hand class; stronger approaches 1."""
    return _PREFLOP_PERCENTILE[preflop_class(hole)]


def preflop_rank(hole: tuple[int, int] | list[int]) -> int:
    """Return an integer rank from 1 (weakest class) through 169 (strongest)."""
    return _PREFLOP_ORDINAL[preflop_class(hole)]


_STRAIGHT_PATTERNS = tuple(0x1F << start for start in range(9)) + (0x100F,)


@lru_cache(maxsize=32768)
def _draw_outs_cached(hole: tuple[int, int], board: tuple[int, ...]) -> tuple[int, ...]:
    """Find one-card straight and flush outs that actually improve the hand."""
    if len(board) not in (3, 4):
        return ()
    available = tuple(card for card in range(52) if card not in hole and card not in board)
    hole_ranks = (1 << (hole[0] % 13)) | (1 << (hole[1] % 13))
    board_ranks = 0
    suit_counts = [0] * 4
    hole_suits = [0] * 4
    for card in hole:
        hole_suits[card // 13] += 1
        suit_counts[card // 13] += 1
    for card in board:
        board_ranks |= 1 << (card % 13)
        suit_counts[card // 13] += 1

    candidates: set[int] = set()

    all_ranks = hole_ranks | board_ranks
    for pattern in _STRAIGHT_PATTERNS:
        if (all_ranks & pattern).bit_count() != 4:
            continue
        if not (hole_ranks & pattern & ~board_ranks):
            continue
        missing = pattern & ~all_ranks
        if not missing:
            continue
        rank = missing.bit_length() - 1
        candidates.update(card for card in available if card % 13 == rank)

    # A flush draw must include a hole card of the suit; a board-only draw is
    # shared by every player and is not a hole-card improvement.
    for suit in range(4):
        if suit_counts[suit] == 4 and hole_suits[suit]:
            candidates.update(card for card in available if card // 13 == suit)

    current = _evaluate_code(hole + board)
    return tuple(sorted(card for card in candidates
                        if _evaluate_code(hole + board + (card,)) > current))


def draw_outs(hole: tuple[int, int] | list[int], board: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Return unseen cards that complete a hole-card draw and improve the hand.

    Rank masks use bitwise OR, so pocket pairs remain one rank instead of
    carrying into the next rank. This detector is shared with policy logic.
    """
    hole_t = tuple(sorted(hole))
    board_t = tuple(sorted(board))
    if len(hole_t) != 2 or len(set(hole_t + board_t)) != len(hole_t) + len(board_t):
        raise ValueError("hole and board must contain distinct cards")
    if any(not 0 <= card < 52 for card in hole_t + board_t):
        raise ValueError("card outside [0, 51]")
    return _draw_outs_cached(hole_t, board_t)


def _range_weight(strength: float, range_strength: float) -> float:
    return math.exp(range_strength * (2.0 * strength - 1.0) * 2.2) if range_strength else 1.0


@lru_cache(maxsize=256)
def _range_weights(range_strength: float) -> dict[str, float]:
    """Reuse the 169 range weights across streets for the same range value."""
    if not range_strength:
        return dict.fromkeys(_PREFLOP_LABELS, 1.0)
    return {label: _range_weight(_PREFLOP_PERCENTILE[label], range_strength)
            for label in _PREFLOP_LABELS}


@lru_cache(maxsize=128)
def _range_acceptance_matrix(range_strength: float) -> tuple[tuple[float, ...], ...]:
    """Precompute normalized rejection thresholds for each concrete card pair."""
    range_weights = _range_weights(range_strength)
    max_weight = math.exp(2.2 * range_strength)
    return tuple(tuple(range_weights[label] / max_weight for label in row)
                 for row in _PREFLOP_CLASS_BY_CARDS)


_POSTFLOP_SAMPLES = 400
_PREFLOP_SAMPLES = 4096
_MASK_64 = 0xFFFFFFFFFFFFFFFF
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15


def _seat_seed(seed: int, index: int) -> int:
    """Derive a stable independent stream for one opponent seat."""
    value = (seed + (index + 1) * _SPLITMIX_GAMMA) & _MASK_64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK_64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK_64
    return value ^ (value >> 31)


@lru_cache(maxsize=8192)
def _seat_seeds(seed: int, opponents: int) -> tuple[int, ...]:
    """Cache stream seeds; their prefixes are stable across opponent counts."""
    return tuple(_seat_seed(seed, index + 1) for index in range(opponents))


def _randbelow(rng: random.Random, stop: int) -> int:
    """Choose an exactly uniform index using the public ``getrandbits`` API."""
    bits = stop.bit_length()
    value = rng.getrandbits(bits)
    while value >= stop:
        value = rng.getrandbits(bits)
    return value


def _equity_seed(hole: tuple[int, int], board: tuple[int, ...],
                 range_strength: float, samples: int) -> int:
    """Stable input-derived seed; does not depend on Python's randomized hash."""
    value = 0xE7017
    # Opponent count is deliberately excluded so per-seat RNG prefixes remain
    # stable when estimating the same hand against different table sizes.
    for item in (len(hole), *hole, len(board), *board,
                 round(range_strength * 1_000_000), samples):
        value = (value * 1_000_003 + int(item) + 97) & 0xFFFFFFFFFFFFFFFF
    return value


def _draw_uniform_cards(remaining: list[int], rng: random.Random,
                        count: int) -> tuple[int, ...]:
    """Draw several uniform cards with one helper call and constant-time swaps."""
    getrandbits = rng.getrandbits
    drawn = []
    for _ in range(count):
        stop = len(remaining)
        bits = stop.bit_length()
        index = getrandbits(bits)
        while index >= stop:
            index = getrandbits(bits)
        drawn.append(remaining[index])
        last = remaining.pop()
        if index < len(remaining):
            remaining[index] = last
    return tuple(drawn)


def _draw_weighted_opponent(remaining: list[int], rng: random.Random,
                            acceptances: tuple[tuple[float, ...], ...]) -> tuple[int, int]:
    """Rejection-sample a legal hand with the requested 169-class weight."""
    while True:
        count = len(remaining)
        index_a = _randbelow(rng, count)
        index_b = _randbelow(rng, count - 1)
        if index_b >= index_a:
            index_b += 1
        card_a, card_b = remaining[index_a], remaining[index_b]
        if rng.random() < acceptances[card_a][card_b]:
            high_index = max(index_a, index_b)
            low_index = min(index_a, index_b)
            last = remaining.pop()
            if high_index < len(remaining):
                remaining[high_index] = last
            last = remaining.pop()
            if low_index < len(remaining):
                remaining[low_index] = last
            return card_a, card_b


def _sample_equity(hole: tuple[int, int], board: tuple[int, ...], opponents: int,
                   range_strength: float, samples: int | None) -> tuple[float, float]:
    """Return a deterministic Monte Carlo share estimate and its standard error."""
    unseen = [card for card in range(52) if card not in hole and card not in board]
    cards_to_deal = opponents * 2 + 5 - len(board)
    if cards_to_deal > len(unseen):
        raise ValueError("too many opponents for the available deck")
    max_samples = _POSTFLOP_SAMPLES if samples is None else samples
    assert max_samples is not None
    seed = _equity_seed(hole, board, range_strength, max_samples)
    seeds = _seat_seeds(seed, opponents)
    # Same-board requests reuse a raw board RNG stream. Uniform ranges may
    # draw the board first because both deal orders have the same distribution;
    # preserving that coupling keeps nested opponent estimates monotone.
    board_rng = random.Random(_equity_seed((), board, 0.0, max_samples))
    opponent_rngs = tuple(random.Random(seat_seed) for seat_seed in seeds)
    acceptances = _range_acceptance_matrix(range_strength) if range_strength else None
    evaluate_hole_rank_suit = _evaluate_hole_rank_suit_from_board_state
    share_total = 0.0
    share_square_total = 0.0
    sample_count = 0
    fixed_state = _board_state(board) if len(board) == 5 else None
    fixed_hero_rank = (evaluate_hole_rank_suit(
        _CARD_RANKS[hole[0]], _CARD_SUITS[hole[0]],
        _CARD_RANKS[hole[1]], _CARD_SUITS[hole[1]], fixed_state)
        if fixed_state is not None else None)
    # A turn has only one unknown board card. Build its packed board states
    # once per equity request rather than sorting and looking them up for every
    # Monte Carlo sample.
    turn_states = None
    if len(board) == 4:
        turn_states = [None] * 52
        for river in unseen:
            turn_states[river] = _board_state_from_valid_cards(
                tuple(sorted(board + (river,))))

    for _ in range(max_samples):
        remaining = unseen.copy()
        missing_board_cards = 5 - len(board)
        if range_strength == 0.0:
            # For a uniform range, drawing cards in either order gives the
            # same complete-deal distribution. Board-first preserves common
            # runouts and nested opponent hands across opponent counts.
            runout = _draw_uniform_cards(remaining, board_rng, missing_board_cards)
            opponent_holes = [_draw_uniform_cards(remaining, rng, 2)
                              for rng in opponent_rngs]
        else:
            # Weighted hands must be selected from the deck before future
            # board cards, so their class weights are not conditioned on the
            # runout.
            opponent_holes = [
                _draw_weighted_opponent(remaining, rng, acceptances)
                for rng in opponent_rngs
            ]
            runout = _draw_uniform_cards(remaining, board_rng, missing_board_cards)

        if fixed_state is not None:
            state = fixed_state
            hero_rank = fixed_hero_rank
        elif turn_states is not None:
            state = turn_states[runout[0]]
            hero_rank = evaluate_hole_rank_suit(
                _CARD_RANKS[hole[0]], _CARD_SUITS[hole[0]],
                _CARD_RANKS[hole[1]], _CARD_SUITS[hole[1]], state)
        else:
            # The evaluator's board state is order-independent. Canonicalizing
            # lets samples from different seats reuse cached packed states.
            final_board = tuple(sorted(board + runout))
            state = _board_state_from_valid_cards(final_board)
            hero_rank = evaluate_hole_rank_suit(
                _CARD_RANKS[hole[0]], _CARD_SUITS[hole[0]],
                _CARD_RANKS[hole[1]], _CARD_SUITS[hole[1]], state)
        hero_category = hero_rank // 759_375
        ties = 0
        share = 1.0
        for opponent_hole in opponent_holes:
            rank = evaluate_hole_rank_suit(
                _CARD_RANKS[opponent_hole[0]], _CARD_SUITS[opponent_hole[0]],
                _CARD_RANKS[opponent_hole[1]], _CARD_SUITS[opponent_hole[1]], state,
                hero_category)
            if rank > hero_rank:
                share = 0.0
                break
            if rank == hero_rank:
                ties += 1
        else:
            share = 1.0 / (ties + 1)
        share_total += share
        share_square_total += share * share
        sample_count += 1

    mean = share_total / sample_count
    if sample_count > 1:
        variance = max(0.0, (share_square_total - sample_count * mean * mean) /
                       (sample_count - 1))
        standard_error = math.sqrt(variance / sample_count)
    else:
        standard_error = 0.0
    return mean, standard_error


@lru_cache(maxsize=64)
def _river_pair_ranks(board: tuple[int, ...]):
    """Precompute all legal opponent hand ranks once per public river."""
    available = [card for card in range(52) if card not in board]
    state = _board_state(board)
    return tuple((card_a, card_b, _PREFLOP_CLASS_BY_CARDS[card_a][card_b],
                  _evaluate_hole_cards_from_board_state(card_a, card_b, state))
                 for card_a, card_b in combinations(available, 2))


@lru_cache(maxsize=8192)
def _river_heads_up_outcomes(hole: tuple[int, int], board: tuple[int, ...],
                             range_strength: float) -> tuple[float, float, float]:
    """Exact weighted win/tie/loss rates against one river opponent."""
    hero_rank = _evaluate_code(hole + board)
    blocked = {hole[0], hole[1]}
    range_weights = _range_weights(range_strength)
    wins = ties = losses = weight_sum = 0.0
    for card_a, card_b, label, rank in _river_pair_ranks(board):
        if card_a in blocked or card_b in blocked:
            continue
        weight = range_weights[label]
        weight_sum += weight
        if rank < hero_rank:
            wins += weight
        elif rank == hero_rank:
            ties += weight
        else:
            losses += weight
    return wins / weight_sum, ties / weight_sum, losses / weight_sum


def _opponent_outcomes(hole: tuple[int, int], board: tuple[int, ...],
                       range_strength: float) -> tuple[float, float, float]:
    """Exact heads-up river outcomes, retained for policy/test compatibility."""
    if len(board) != 5:
        raise ValueError("exact opponent outcomes require a five-card river")
    return _river_heads_up_outcomes(tuple(sorted(hole)), tuple(sorted(board)), range_strength)


@lru_cache(maxsize=32768)
def _estimate_cached(hole: tuple[int, int], board: tuple[int, ...], opponents: int,
                     range_strength: float) -> float:
    # The legacy argument remains in the public signature. Future draws are now
    # part of the showdown deal, so applying a separate draw boost would count
    # them twice.
    if len(board) == 5 and opponents == 1:
        if _evaluate_code(board) == _rank_code(8, 14):
            return 0.5
        win, tie, _lose = _river_heads_up_outcomes(hole, board, range_strength)
        return win + 0.5 * tie
    if len(board) == 5 and _evaluate_code(board) == _rank_code(8, 14):
        return 1.0 / (opponents + 1)
    samples = _PREFLOP_SAMPLES if not board else None
    return _sample_equity(hole, board, opponents, range_strength, samples)[0]


def postflop_equity(hole: tuple[int, int] | list[int], board: tuple[int, ...] | list[int],
                    opponents: int = 1, range_strength: float = 0.0,
                    draw_respect: float = 0.5) -> float:
    """Estimate showdown equity by sharing complete deals from the unseen deck.

    ``range_strength`` is 0 for a wide/random range and 1 for a very tight
    range. Heads-up rivers are enumerated exactly; incomplete boards and
    multiway rivers use deterministic Monte Carlo samples. ``draw_respect`` is
    retained for callers that use the older signature; runouts now account for
    future draws directly, so this argument no longer changes the estimate.
    """
    hole_t = tuple(sorted(hole))
    board_t = tuple(sorted(board))
    if len(hole_t) != 2 or len(set(hole_t + board_t)) != len(hole_t + board_t):
        raise ValueError("hole and board must contain distinct cards")
    if any(not isinstance(card, int) or not 0 <= card < 52 for card in hole_t + board_t):
        raise ValueError("card outside [0, 51]")
    if len(board_t) not in (0, 3, 4, 5):
        raise ValueError("board must contain 0, 3, 4 or 5 cards")
    if opponents < 1:
        raise ValueError("opponents must be at least one")
    if 2 * opponents + 7 > 52:
        raise ValueError("too many opponents for the available deck")
    if not 0.0 <= range_strength <= 1.0 or not 0.0 <= draw_respect <= 1.0:
        raise ValueError("range_strength and draw_respect must be in [0,1]")
    return _estimate_cached(hole_t, board_t, opponents, float(range_strength))


def estimate_equity(hole: tuple[int, int] | list[int], board: tuple[int, ...] | list[int],
                    opponents: int = 1, opponent_range: float = 0.0,
                    draw_respect: float = 0.5) -> float:
    """Alias with the opponent range expressed as a 0..1 strength factor."""
    return postflop_equity(hole, board, opponents, opponent_range, draw_respect)

