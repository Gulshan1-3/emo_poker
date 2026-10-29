"""Unit tests for GTO 6-Max Positional Ranges and Multi-Way Position Tracking."""

import unittest

from emo_poker.engine.card import Card
from emo_poker.engine.ranges import (
    cards_to_notation,
    get_6max_position,
    is_hand_in_position_range,
    BTN_RANGE,
    UTG_RANGE,
    CO_RANGE,
)


class TestPositionalRanges(unittest.TestCase):
    def test_cards_to_notation_pairs(self):
        c1 = Card.from_str("As")
        c2 = Card.from_str("Ah")
        self.assertEqual(cards_to_notation(c1, c2), "AA")

        c3 = Card.from_str("8c")
        c4 = Card.from_str("8d")
        self.assertEqual(cards_to_notation(c3, c4), "88")

    def test_cards_to_notation_suited(self):
        c1 = Card.from_str("Ah")
        c2 = Card.from_str("Kh")
        self.assertEqual(cards_to_notation(c1, c2), "AKs")

        # Reversed order input
        c3 = Card.from_str("9s")
        c4 = Card.from_str("Js")
        self.assertEqual(cards_to_notation(c3, c4), "J9s")

    def test_cards_to_notation_offsuit(self):
        c1 = Card.from_str("Kd")
        c2 = Card.from_str("Qh")
        self.assertEqual(cards_to_notation(c1, c2), "KQo")

    def test_get_6max_position_full_ring(self):
        seats = [0, 1, 2, 3, 4, 5]
        dealer = 0
        # Clockwise from dealer: 0: BTN, 1: SB, 2: BB, 3: UTG, 4: MP, 5: CO
        self.assertEqual(get_6max_position(0, dealer, seats), "BTN")
        self.assertEqual(get_6max_position(1, dealer, seats), "SB")
        self.assertEqual(get_6max_position(2, dealer, seats), "BB")
        self.assertEqual(get_6max_position(3, dealer, seats), "UTG")
        self.assertEqual(get_6max_position(4, dealer, seats), "MP")
        self.assertEqual(get_6max_position(5, dealer, seats), "CO")

    def test_get_6max_position_short_handed(self):
        seats = [1, 3, 5]
        dealer = 1
        # 1: BTN, 3: SB, 5: BB (since 3 players)
        self.assertEqual(get_6max_position(1, dealer, seats), "BTN")
        self.assertEqual(get_6max_position(3, dealer, seats), "SB")
        self.assertEqual(get_6max_position(5, dealer, seats), "BB")

    def test_is_hand_in_position_range(self):
        aa = [Card.from_str("As"), Card.from_str("Ah")]
        trash_72o = [Card.from_str("7d"), Card.from_str("2c")]
        speculative_k8s = [Card.from_str("Kh"), Card.from_str("8h")]

        # AA is open in all positions
        self.assertTrue(is_hand_in_position_range(aa, "UTG"))
        self.assertTrue(is_hand_in_position_range(aa, "BTN"))

        # 7-2 offsuit is never in UTG or BTN GTO opening ranges
        self.assertFalse(is_hand_in_position_range(trash_72o, "UTG"))
        self.assertFalse(is_hand_in_position_range(trash_72o, "BTN"))

        # K8s is folded UTG, but open on BTN and CO
        self.assertFalse(is_hand_in_position_range(speculative_k8s, "UTG"))
        self.assertTrue(is_hand_in_position_range(speculative_k8s, "CO"))
        self.assertTrue(is_hand_in_position_range(speculative_k8s, "BTN"))

    def test_range_hierarchy(self):
        # UTG should be subset of MP, which is subset of CO, which is subset of BTN
        self.assertTrue(UTG_RANGE.issubset(CO_RANGE))
        self.assertTrue(CO_RANGE.issubset(BTN_RANGE))
        self.assertLess(len(UTG_RANGE), len(CO_RANGE))
        self.assertLess(len(CO_RANGE), len(BTN_RANGE))


if __name__ == "__main__":
    unittest.main()
