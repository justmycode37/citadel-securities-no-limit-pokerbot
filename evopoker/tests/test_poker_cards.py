import unittest

from evopoker.cards import Deck, card_text, cards_text, parse_card, shuffled_deck


class CardsTests(unittest.TestCase):
    def test_round_trip_and_deterministic_deck(self):
        self.assertEqual(parse_card("As"), parse_card("AS"))
        self.assertEqual(card_text(parse_card("Td")), "Td")
        self.assertEqual(cards_text([parse_card("As"), parse_card("2c")]), "As 2c")
        self.assertEqual(shuffled_deck(1234), shuffled_deck(1234))
        self.assertEqual(set(shuffled_deck(1234)), set(range(52)))

    def test_deck_draw_cursor(self):
        deck = Deck("repeatable")
        first = deck.draw(2)
        self.assertEqual(len(first), 2)
        self.assertEqual(deck.remaining, 50)
        self.assertEqual(deck.cards[:2], first)
        with self.assertRaises(ValueError):
            deck.draw(51)


if __name__ == "__main__":
    unittest.main()
