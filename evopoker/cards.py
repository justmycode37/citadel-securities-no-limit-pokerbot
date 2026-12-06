"""Card and deck utilities for evopoker.

Cards are compact integers in [0, 51].  The low thirteen values are ranks
2..A in clubs, the next thirteen in diamonds, and so on.
"""

from __future__ import annotations

import random
from typing import Iterable

RANKS = "23456789TJQKA"
SUITS = "cdhs"
FULL_DECK = tuple(range(52))


def rank(card: int) -> int:
    """Return a card rank in the range 2..14."""
    _check_card(card)
    return card % 13 + 2


def suit(card: int) -> int:
    """Return a suit index in clubs, diamonds, hearts, spades order."""
    _check_card(card)
    return card // 13


def _check_card(card: int) -> None:
    if not isinstance(card, int) or not 0 <= card < 52:
        raise ValueError(f"card must be an integer in [0, 51], got {card!r}")


def card_text(card: int) -> str:
    _check_card(card)
    return RANKS[card % 13] + SUITS[card // 13]


def parse_card(value: str) -> int:
    value = value.strip()
    if len(value) != 2:
        raise ValueError(f"invalid card: {value!r}")
    try:
        return SUITS.index(value[1].lower()) * 13 + RANKS.index(value[0].upper())
    except ValueError as exc:
        raise ValueError(f"invalid card: {value!r}") from exc


def cards_text(cards: Iterable[int]) -> str:
    return " ".join(card_text(card) for card in cards)


def shuffled_deck(seed: int | str | bytes | None = None) -> list[int]:
    """Return a reproducibly shuffled 52-card deck.

    A local RNG is used so deck generation never mutates global random state.
    """
    deck = list(FULL_DECK)
    random.Random(seed).shuffle(deck)
    return deck


class Deck:
    """Small mutable deck wrapper useful to callers dealing multiple hands."""

    __slots__ = ("cards", "_cursor")

    def __init__(self, seed: int | str | bytes | None = None):
        self.cards = shuffled_deck(seed)
        self._cursor = 0

    def draw(self, count: int = 1) -> list[int]:
        if count < 0 or self._cursor + count > 52:
            raise ValueError("not enough cards remaining")
        start = self._cursor
        self._cursor += count
        return self.cards[start:self._cursor]

    @property
    def remaining(self) -> int:
        return 52 - self._cursor
