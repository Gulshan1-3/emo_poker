"""Unit tests for bot strategic improvements:
1. Multiway Turn/River Fold Discipline (Hand #314 Leak)
2. Flop Check-Raise Semi-Bluffing (Combo/OESD/Flush Draws)
3. Persistent Cross-Table Opponent Profiling (JSON HUD store)
4. Sequoia PokerBot Synchronization & Sub-0.2ms Latency Guarantee
"""

import os
import random
import time
import unittest
from unittest.mock import MagicMock

from emo_poker.agents.opponent_modeler import (
    FullEmoPokerAgent,
    OpponentProfile,
    OpponentProfileStore,
    OpponentTelemetry,
    detect_draw_outs,
)
from emo_poker.engine.card import Card
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame, Street
from sequoia_pokerbot import FastCard, Rank, Suit, SequoiaPokerBot, detect_flop_draw_outs


class TestBotImprovements(unittest.TestCase):
    def setUp(self):
        self.test_json = "data/test_opponent_profiles.json"
        if os.path.exists(self.test_json):
            os.remove(self.test_json)

    def tearDown(self):
        if os.path.exists(self.test_json):
            os.remove(self.test_json)

    # =========================================================================
    # 1. Multiway Turn/River Fold Discipline
    # =========================================================================
    def test_multiway_turn_underpair_fold(self):
        """In multiway pot (3+ players), underpair (77 on K-9-8-4) folds to 30% pot bet."""
        rng = random.Random(42)
        agent = FullEmoPokerAgent(name="Hero", rng=rng)
        game = PokerGame()
        hero = game.players[agent.player_id]
        hero.hole_cards = [Card.from_str("7h"), Card.from_str("7s")]
        game.board = [
            Card.from_str("Kd"),
            Card.from_str("9c"),
            Card.from_str("8s"),
            Card.from_str("4h"),
        ]
        game.pot = 1000
        game.current_high_bet = 300
        hero.current_bet = 0
        game.big_blind = 20

        legal = [Action(ActionType.FOLD), Action(ActionType.CALL)]

        # Multiway (num_opponents = 2) -> Hero must strictly fold
        action = agent.select_action(game, legal, num_opponents=2)
        self.assertEqual(action.action_type, ActionType.FOLD)

    def test_multiway_turn_top_pair_defends(self):
        """In multiway pot, Hero with Top Pair (AK on K-9-8-4) defends rather than auto-folding."""
        rng = random.Random(42)
        agent = FullEmoPokerAgent(name="Hero", rng=rng)
        game = PokerGame()
        hero = game.players[agent.player_id]
        hero.hole_cards = [Card.from_str("Ah"), Card.from_str("Ks")]
        game.board = [
            Card.from_str("Kd"),
            Card.from_str("9c"),
            Card.from_str("8s"),
            Card.from_str("4h"),
        ]
        game.pot = 1000
        game.current_high_bet = 300
        hero.current_bet = 0
        game.big_blind = 20

        legal = [Action(ActionType.FOLD), Action(ActionType.CALL)]
        action = agent.select_action(game, legal, num_opponents=2)
        self.assertEqual(action.action_type, ActionType.CALL)

    # =========================================================================
    # 2. Flop Check-Raise Semi-Bluffing & Draw Detection
    # =========================================================================
    def test_detect_draw_outs_combo_monster(self):
        """Js Ts on 9s 8s 2d has Open-Ended Straight Draw + Flush Draw = 15 outs."""
        hole = [Card.from_str("Js"), Card.from_str("Ts")]
        board = [Card.from_str("9s"), Card.from_str("8s"), Card.from_str("2d")]
        outs, is_flush, is_oesd = detect_draw_outs(hole, board)

        self.assertTrue(is_flush)
        self.assertTrue(is_oesd)
        self.assertGreaterEqual(outs, 12)

    def test_flop_check_raise_on_combo_monster(self):
        """Facing a bet out of position with 12+ outs combo draw, Hero always check-raises."""
        rng = random.Random(42)
        agent = FullEmoPokerAgent(name="Hero", rng=rng)
        game = PokerGame()
        hero = game.players[agent.player_id]
        hero.hole_cards = [Card.from_str("Js"), Card.from_str("Ts")]
        game.board = [Card.from_str("9s"), Card.from_str("8s"), Card.from_str("2d")]
        game.pot = 200
        game.current_high_bet = 50
        hero.current_bet = 0
        game.big_blind = 20

        legal = [Action(ActionType.FOLD), Action(ActionType.CALL), Action(ActionType.RAISE)]
        action = agent.select_action(game, legal, num_opponents=1)
        self.assertEqual(action.action_type, ActionType.RAISE)

    def test_flop_check_raise_semi_bluff_frequency(self):
        """With 8-out OESD, Hero check-raises semi-bluff with calibrated ~18% frequency."""
        hole = [Card.from_str("Jh"), Card.from_str("Tc")]
        board = [Card.from_str("9s"), Card.from_str("8d"), Card.from_str("2c")]
        outs, is_flush, is_oesd = detect_draw_outs(hole, board)
        self.assertTrue(is_oesd)
        self.assertEqual(outs, 8)

        # Seed 8 generates roll < 0.18 -> triggers semi-bluff raise
        agent_raise = FullEmoPokerAgent(name="Hero", rng=random.Random(8), mc_sims=30)
        game_raise = PokerGame()
        hero_raise = game_raise.players[agent_raise.player_id]
        hero_raise.hole_cards = hole
        game_raise.board = board
        game_raise.pot = 200
        game_raise.current_high_bet = 50
        hero_raise.current_bet = 0
        game_raise.big_blind = 20

        legal = [Action(ActionType.FOLD), Action(ActionType.CALL), Action(ActionType.RAISE)]
        action_raise = agent_raise.select_action(game_raise, legal, num_opponents=1)
        self.assertEqual(action_raise.action_type, ActionType.RAISE)

        # Seed 0 generates roll >= 0.18 -> defends via pot-odds call rather than semi-bluff raise
        agent_call = FullEmoPokerAgent(name="Hero", rng=random.Random(0), mc_sims=30)
        game_call = PokerGame()
        hero_call = game_call.players[agent_call.player_id]
        hero_call.hole_cards = hole
        game_call.board = board
        game_call.pot = 200
        game_call.current_high_bet = 50
        hero_call.current_bet = 0
        game_call.big_blind = 20

        action_call = agent_call.select_action(game_call, legal, num_opponents=1)
        self.assertEqual(action_call.action_type, ActionType.CALL)

    # =========================================================================
    # 3. Persistent Cross-Table Opponent Profiling
    # =========================================================================
    def test_persistent_opponent_profile_save_and_load(self):
        """Opponent HUD profile saves to JSON and loads accurately."""
        store = OpponentProfileStore(filepath=self.test_json)
        telem = OpponentTelemetry(
            hands_observed=40,
            hands_vpip=28,
            hands_pfr=20,
            total_bets_raises=55,
            total_calls=12,
            recent_drawdown_bb=110.0,
            recent_bad_beats=2,
            tilt_probability=0.68,
        )
        store.update_from_telemetry("Bertabot", telem)

        # Reload in a new store instance
        new_store = OpponentProfileStore(filepath=self.test_json)
        self.assertIn("Bertabot", new_store.profiles)
        prof = new_store.profiles["Bertabot"]
        self.assertEqual(prof.hands_observed, 40)
        self.assertEqual(prof.hands_vpip, 28)
        self.assertEqual(prof.aggression_factor, 55 / 12)
        self.assertAlmostEqual(prof.tilt_probability, 0.68, places=2)

    def test_agent_preactivates_tilt_exploitation_on_known_maniac(self):
        """When encountering a known tilted/hyper-aggressive bot, Hero exploits from Hand #1."""
        store = OpponentProfileStore(filepath=self.test_json)
        telem = OpponentTelemetry(
            hands_observed=50,
            hands_vpip=35,
            hands_pfr=30,
            total_bets_raises=80,
            total_calls=15,
            recent_drawdown_bb=120.0,
            recent_bad_beats=3,
            tilt_probability=0.75,
        )
        store.update_from_telemetry("Aggro_Isolator_MIT", telem)

        agent = FullEmoPokerAgent(name="Hero")
        agent.opp_store = store
        self.assertFalse(agent.opponent_tilted)

        # Table joins villain
        agent.load_opponent_profile("Aggro_Isolator_MIT")
        self.assertTrue(agent.opponent_tilted)
        self.assertAlmostEqual(agent.opp_telemetry.tilt_probability, 0.75, places=2)

    # =========================================================================
    # 4. Sequoia PokerBot Synchronization & Latency
    # =========================================================================
    def test_sequoia_multiway_turn_discipline(self):
        """Sequoia bot folds underpair on turn in multiway pot."""
        bot = SequoiaPokerBot()
        hole = [FastCard(Rank.SEVEN, Suit.HEARTS), FastCard(Rank.SEVEN, Suit.SPADES)]
        board = [
            FastCard(Rank.KING, Suit.DIAMONDS),
            FastCard(Rank.NINE, Suit.CLUBS),
            FastCard(Rank.EIGHT, Suit.SPADES),
            FastCard(Rank.FOUR, Suit.HEARTS),
        ]
        decision = bot.select_action(
            hole_cards=hole,
            board=board,
            legal_actions=["fold", "call"],
            pot=1000,
            to_call=300,
            stack=2000,
            big_blind=20,
            num_opponents=2,
        )
        self.assertEqual(decision["action"], "fold")

    def test_sequoia_flop_draw_check_raise(self):
        """Sequoia bot check-raises combo draw on flop."""
        bot = SequoiaPokerBot()
        hole = [FastCard(Rank.JACK, Suit.SPADES), FastCard(Rank.TEN, Suit.SPADES)]
        board = [
            FastCard(Rank.NINE, Suit.SPADES),
            FastCard(Rank.EIGHT, Suit.SPADES),
            FastCard(Rank.TWO, Suit.DIAMONDS),
        ]
        decision = bot.select_action(
            hole_cards=hole,
            board=board,
            legal_actions=["fold", "call", "raise"],
            pot=200,
            to_call=50,
            stack=2000,
            big_blind=20,
            num_opponents=1,
        )
        self.assertEqual(decision["action"], "raise")

    def test_sequoia_sub_millisecond_latency(self):
        """Sequoia bot decision latency must be < 200 microseconds (< 0.2ms)."""
        bot = SequoiaPokerBot()
        deck = [FastCard(Rank(r), Suit(s)) for r in range(2, 15) for s in range(4)]
        start = time.perf_counter()
        n = 500
        for i in range(n):
            sampled = random.sample(deck, 7)
            bot.select_action(
                hole_cards=sampled[:2],
                board=sampled[2:],
                legal_actions=["fold", "call", "raise"],
                pot=400,
                to_call=60,
                stack=2000,
                big_blind=20,
                num_opponents=max(1, i % 4),
            )
        elapsed = time.perf_counter() - start
        avg_us = (elapsed / n) * 1_000_000.0
        self.assertLess(avg_us, 200.0, f"Average latency {avg_us:.2f}us exceeded 200us target!")

    # =========================================================================
    # 6. Leak Plug Verification Tests (Hand #10464 & Hand #10555)
    # =========================================================================
    def test_one_pair_stack_off_cap_turn_folds(self):
        """Plugging Hand #10464: Hero folds Top Pair Weak Kicker facing heavy turn shove (> 30 BB)."""
        agent = FullEmoPokerAgent(name="Hero", mc_sims=35)
        game = PokerGame()
        hero = game.players[agent.player_id]
        hero.hole_cards = [Card.from_str("Ac"), Card.from_str("Ts")]
        game.board = [Card.from_str("As"), Card.from_str("2d"), Card.from_str("7d"), Card.from_str("Jh")]
        game.pot = 1500
        hero.stack = 1200
        game.current_high_bet = 800  # 40 BBs bet
        hero.current_bet = 0
        game.big_blind = 20

        legal = [Action(ActionType.FOLD), Action(ActionType.CALL)]
        action = agent.select_action(game, legal, num_opponents=1)
        self.assertEqual(action.action_type, ActionType.FOLD)

    def test_counterfeited_two_pair_river_defense(self):
        """Plugging Hand #10555: Hero folds counterfeited two pair on paired river board facing > 25% pot bet."""
        agent = FullEmoPokerAgent(name="Hero", mc_sims=35)
        game = PokerGame()
        hero = game.players[agent.player_id]
        hero.hole_cards = [Card.from_str("Js"), Card.from_str("As")]
        game.board = [
            Card.from_str("5h"),
            Card.from_str("Ks"),
            Card.from_str("Ad"),
            Card.from_str("8d"),
            Card.from_str("Kd"),
        ]
        game.pot = 1200
        game.current_high_bet = 400  # 33% pot bet
        hero.current_bet = 0
        game.big_blind = 20

        legal = [Action(ActionType.FOLD), Action(ActionType.CALL)]
        action = agent.select_action(game, legal, num_opponents=1)
        self.assertEqual(action.action_type, ActionType.FOLD)


if __name__ == "__main__":
    unittest.main()

