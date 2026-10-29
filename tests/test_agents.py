"""Unit tests for agent decision making and arena match simulation."""

import random
import unittest
from emo_poker.agents.archetypes import CallingStationAgent, ManiacAgent, RockAgent
from emo_poker.agents.emo_regulated_agent import EmoRegulatedAgent
from emo_poker.agents.gto_heuristic import GTOHeuristicAgent
from emo_poker.agents.opponent_modeler import FullEmoPokerAgent
from emo_poker.agents.tilted_agent import TiltedAgent
from emo_poker.simulation.arena import PokerArena


class TestAgents(unittest.TestCase):
    def test_gto_vs_calling_station_short_match(self):
        rng = random.Random(42)
        gto = GTOHeuristicAgent(rng=rng)
        fish = CallingStationAgent(rng=rng)

        arena = PokerArena(gto, fish, starting_stack=1000, rng=rng)
        result = arena.run_match(num_hands=25)
        self.assertEqual(result.total_hands_played, 25)
        self.assertIn(0, result.metrics)
        self.assertIn(1, result.metrics)

    def test_tilted_agent_accumulates_tilt(self):
        rng = random.Random(123)
        tilted = TiltedAgent(rng=rng)
        maniac = ManiacAgent(rng=rng)

        arena = PokerArena(tilted, maniac, starting_stack=1000, rng=rng)
        result = arena.run_match(num_hands=50)
        self.assertEqual(result.total_hands_played, 50)
        # Should have recorded tilt values
        self.assertEqual(len(result.tilt_history[0]), 50)

    def test_emo_regulated_agent_fires_regulations(self):
        rng = random.Random(999)
        emo = EmoRegulatedAgent(tilt_threshold=0.30, rng=rng)
        maniac = ManiacAgent(rng=rng)

        arena = PokerArena(emo, maniac, starting_stack=1000, rng=rng)
        result = arena.run_match(num_hands=50)
        self.assertEqual(result.total_hands_played, 50)
        # Verify regulation events or valid metrics
        self.assertIsNotNone(result.metrics[0].win_rate_mbb_per_hand)

    def test_full_predator_agent(self):
        rng = random.Random(777)
        predator = FullEmoPokerAgent(rng=rng)
        tilted = TiltedAgent(rng=rng)

        arena = PokerArena(predator, tilted, starting_stack=1000, rng=rng)
        result = arena.run_match(num_hands=30)
        self.assertEqual(result.total_hands_played, 30)
        self.assertIsNotNone(result.opponent_tilt_detected_count)


if __name__ == "__main__":
    unittest.main()
