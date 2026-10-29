"""Unit tests for Tournament League and Competitor Bots."""

import random
import unittest

from emo_poker.engine.game import Action, ActionType, PokerGame
from emo_poker.tournaments.competitors import (
    AdaptiveExploiterBot,
    AggroIsolatorBot,
    DeepCFRGTOBot,
)
from emo_poker.tournaments.league import TournamentLeague
from emo_poker.tournaments.slumbot_client import SlumbotAPIClient


class TestTournaments(unittest.TestCase):
    def setUp(self):
        self.game = PokerGame(starting_stacks=(1000, 1000))
        self.game.start_new_hand()

    def test_slumbot_card_parsing(self):
        client = SlumbotAPIClient()
        cards = client.parse_card_strings(["As", "Kh", "2c"])
        self.assertEqual(len(cards), 3)
        self.assertEqual(str(cards[0]), "As")
        self.assertEqual(str(cards[1]), "Kh")
        self.assertEqual(str(cards[2]), "2c")

    def test_deep_cfr_gto_bot_selection(self):
        bot = DeepCFRGTOBot()
        legal = self.game.get_legal_actions()
        action = bot.select_action(self.game, legal)
        self.assertIsInstance(action, Action)
        self.assertIn(action.action_type, [a.action_type for a in legal])

    def test_aggro_isolator_bot_selection(self):
        bot = AggroIsolatorBot()
        legal = self.game.get_legal_actions()
        action = bot.select_action(self.game, legal)
        self.assertIsInstance(action, Action)
        self.assertIn(action.action_type, [a.action_type for a in legal])

    def test_adaptive_exploiter_bot_selection(self):
        bot = AdaptiveExploiterBot()
        legal = self.game.get_legal_actions()
        action = bot.select_action(self.game, legal)
        self.assertIsInstance(action, Action)
        self.assertIn(action.action_type, [a.action_type for a in legal])

    def test_mini_tournament_league(self):
        rng = random.Random(42)
        b1 = DeepCFRGTOBot(name="Bot_A", rng=rng)
        b2 = AggroIsolatorBot(name="Bot_B", rng=rng)
        b3 = AdaptiveExploiterBot(name="Bot_C", rng=rng)

        league = TournamentLeague(
            agents=[b1, b2, b3],
            hands_per_match=10,
            starting_stack=1000,
            big_blind=10,
            rng=rng,
        )
        standings = league.run_tournament(verbose=False)
        self.assertEqual(len(standings), 3)
        # Verify points and matches played
        for entry in standings:
            self.assertEqual(entry.matches_played, 2)
            self.assertGreaterEqual(entry.points, 0)


if __name__ == "__main__":
    unittest.main()
