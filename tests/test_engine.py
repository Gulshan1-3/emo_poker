"""Tests for card, deck, and hand evaluation logic."""

import unittest
from emo_poker.engine.card import Card, Rank, Suit
from emo_poker.engine.deck import Deck
from emo_poker.engine.evaluator import (
    HandType,
    compare_hands,
    evaluate_hand,
    calculate_equity_monte_carlo,
    calculate_equity_multiway,
)


class TestCardAndDeck(unittest.TestCase):
    def test_card_creation_and_string(self):
        c = Card.from_str("As")
        self.assertEqual(c.rank, Rank.ACE)
        self.assertEqual(c.suit, Suit.SPADES)
        self.assertEqual(str(c), "As")

        c2 = Card.from_str("10h")
        self.assertEqual(c2.rank, Rank.TEN)
        self.assertEqual(c2.suit, Suit.HEARTS)
        self.assertEqual(str(c2), "Th")

    def test_deck_operations(self):
        deck = Deck()
        self.assertEqual(deck.remaining_count, 52)
        c = deck.draw(5)
        self.assertEqual(len(c), 5)
        self.assertEqual(deck.remaining_count, 47)


class TestHandEvaluation(unittest.TestCase):
    def test_hand_rankings(self):
        # Royal flush
        royal = [Card.from_str(s) for s in ["As", "Ks", "Qs", "Js", "Ts"]]
        score, name = evaluate_hand(royal)
        self.assertEqual(score[0], HandType.STRAIGHT_FLUSH)
        self.assertEqual(score[1], 14)

        # Full House (Kings full of Jacks)
        fh = [Card.from_str(s) for s in ["Kh", "Kd", "Ks", "Jc", "Jh"]]
        score, name = evaluate_hand(fh)
        self.assertEqual(score[0], HandType.FULL_HOUSE)
        self.assertEqual(score[1], 13)
        self.assertEqual(score[2], 11)

        # Ace-low straight
        wheel = [Card.from_str(s) for s in ["5d", "4c", "3s", "2h", "Ac"]]
        score, name = evaluate_hand(wheel)
        self.assertEqual(score[0], HandType.STRAIGHT)
        self.assertEqual(score[1], 5)

        # Flush beats straight
        flush = [Card.from_str(s) for s in ["2s", "6s", "8s", "Js", "As"]]
        self.assertEqual(compare_hands(flush, wheel), 1)

    def test_7_card_evaluation(self):
        # 7 cards containing a flush
        seven_cards = [Card.from_str(s) for s in ["Ah", "Kh", "2h", "5h", "9h", "Kd", "Qc"]]
        score, name = evaluate_hand(seven_cards)
        self.assertEqual(score[0], HandType.FLUSH)
        self.assertEqual(score[1], 14)

    def test_equity_monte_carlo(self):
        # Pocket Aces vs 7-2 offsuit on dry board
        aa = [Card.from_str("As"), Card.from_str("Ah")]
        seven_two = [Card.from_str("7d"), Card.from_str("2c")]
        board = [Card.from_str("Ks"), Card.from_str("8h"), Card.from_str("3d")]
        win, tie, loss = calculate_equity_monte_carlo(aa, board, seven_two, num_simulations=200)
        # AA should heavily dominate 7-2 on K-8-3
        self.assertGreater(win, 0.8)

    def test_calculate_equity_multiway(self):
        # Pocket Aces on dry board vs 1, 2, and 4 opponents
        aa = [Card.from_str("As"), Card.from_str("Ah")]
        board = [Card.from_str("Ks"), Card.from_str("8h"), Card.from_str("3d")]

        # 1 opponent
        w1, t1, l1 = calculate_equity_multiway(aa, board, num_opponents=1, num_simulations=150)
        self.assertAlmostEqual(w1 + t1 + l1, 1.0, places=4)
        self.assertGreater(w1, 0.75)

        # 2 opponents
        w2, t2, l2 = calculate_equity_multiway(aa, board, num_opponents=2, num_simulations=150)
        self.assertAlmostEqual(w2 + t2 + l2, 1.0, places=4)

        # 4 opponents
        w4, t4, l4 = calculate_equity_multiway(aa, board, num_opponents=4, num_simulations=150)
        self.assertAlmostEqual(w4 + t4 + l4, 1.0, places=4)

        # Multi-way equity must monotonically decrease as opponent count increases
        self.assertGreater(w1, w2)
        self.assertGreater(w2, w4)


class TestPokerGame(unittest.TestCase):
    def test_preflop_fold(self):
        from emo_poker.engine.game import PokerGame, Action, ActionType
        game = PokerGame()
        game.start_new_hand()
        summary = game.step(Action(ActionType.FOLD))
        self.assertTrue(game.is_hand_over())
        self.assertIsNotNone(summary)
        self.assertEqual(len(summary.winners), 1)

    def test_full_checkdown(self):
        from emo_poker.engine.game import PokerGame, Action, ActionType, Street
        game = PokerGame()
        game.start_new_hand()
        # Preflop: SB calls, BB checks
        game.step(Action(ActionType.CALL, 10))
        game.step(Action(ActionType.CHECK))
        self.assertEqual(game.street, Street.FLOP)
        self.assertEqual(len(game.board), 3)

        # Flop: both check
        game.step(Action(ActionType.CHECK))
        game.step(Action(ActionType.CHECK))
        self.assertEqual(game.street, Street.TURN)
        self.assertEqual(len(game.board), 4)

        # Turn: both check
        game.step(Action(ActionType.CHECK))
        game.step(Action(ActionType.CHECK))
        self.assertEqual(game.street, Street.RIVER)
        self.assertEqual(len(game.board), 5)

        # River: both check
        game.step(Action(ActionType.CHECK))
        summary = game.step(Action(ActionType.CHECK))
        self.assertTrue(game.is_hand_over())
        self.assertTrue(summary.showdown_occurred)
        self.assertEqual(sum(p.stack for p in game.players), 2000)


if __name__ == "__main__":
    unittest.main()
