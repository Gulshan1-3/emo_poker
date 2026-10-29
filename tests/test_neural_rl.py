"""Unit tests for Stage 2 Neural RL components."""

import unittest
import torch

from emo_poker.affective.state import AffectiveState
from emo_poker.engine.game import Action, ActionType, PokerGame
from emo_poker.neural.encoding import FEATURE_DIM, NUM_ACTIONS, StateEncoder
from emo_poker.neural.network import AffectiveActorCriticNetwork
from emo_poker.neural.replay_buffer import BatchBuffer, TrajectoryBuffer
from emo_poker.neural.trainer import SelfPlayA2CTrainer
from emo_poker.agents.neural_agent import NeuralPokerAgent


class TestNeuralRL(unittest.TestCase):
    def setUp(self):
        self.game = PokerGame(starting_stacks=(1000, 1000))
        self.game.start_new_hand()
        self.aff_state = AffectiveState(tilt=0.5, composure=0.6, risk_sensitivity=0.7, fatigue=0.1)

    def test_state_encoder_dimensions(self):
        tensor = StateEncoder.encode(self.game, player_id=0, affective_state=self.aff_state)
        self.assertEqual(tensor.shape, (FEATURE_DIM,))
        self.assertEqual(tensor.dtype, torch.float32)
        # Check that affective state vector is present at the end
        self.assertAlmostEqual(tensor[-4].item(), 0.5, places=3)
        self.assertAlmostEqual(tensor[-3].item(), 0.6, places=3)
        self.assertAlmostEqual(tensor[-2].item(), 0.7, places=3)
        self.assertAlmostEqual(tensor[-1].item(), 0.1, places=3)

    def test_action_masking(self):
        # Preflop SB facing BB: can call, raise, fold, all-in
        mask = StateEncoder.get_action_mask(self.game, player_id=self.game.button)
        self.assertEqual(mask.shape, (NUM_ACTIONS,))
        self.assertTrue(mask[1])  # Check/Call
        self.assertTrue(mask[0])  # Fold (facing BB)

    def test_network_forward_and_masking(self):
        net = AffectiveActorCriticNetwork()
        x = StateEncoder.encode(self.game, player_id=0, affective_state=self.aff_state)
        mask = StateEncoder.get_action_mask(self.game, player_id=0)

        probs, val = net(x, mask)
        self.assertEqual(probs.shape, (1, NUM_ACTIONS))
        self.assertEqual(val.shape, (1,))
        self.assertAlmostEqual(probs.sum().item(), 1.0, places=4)

        # Illegal actions should have zero probability
        for idx in range(NUM_ACTIONS):
            if not mask[idx]:
                self.assertAlmostEqual(probs[0, idx].item(), 0.0, places=5)

    def test_trainer_gradient_step(self):
        trainer = SelfPlayA2CTrainer()
        # Create dummy batch
        batch_size = 4
        states = torch.randn(batch_size, FEATURE_DIM)
        actions = torch.randint(0, NUM_ACTIONS, (batch_size,))
        masks = torch.ones(batch_size, NUM_ACTIONS, dtype=torch.bool)
        returns = torch.tensor([1.0, -1.0, 0.5, -0.5])
        advantages = torch.tensor([0.8, -0.7, 0.4, -0.3])
        old_log_probs = torch.tensor([-1.2, -1.5, -0.9, -1.1])

        dummy_batch = {
            "states": states,
            "actions": actions,
            "action_masks": masks,
            "returns": returns,
            "advantages": advantages,
            "old_log_probs": old_log_probs,
        }

        metrics = trainer.update_parameters(dummy_batch)
        self.assertIn("total_loss", metrics)
        self.assertIn("policy_loss", metrics)
        self.assertIn("value_loss", metrics)

    def test_neural_agent_action_selection(self):
        net = AffectiveActorCriticNetwork()
        agent = NeuralPokerAgent(name="TestNeural", network=net)
        legal_actions = self.game.get_legal_actions()

        action = agent.select_action(self.game, legal_actions)
        self.assertIsInstance(action, Action)
        self.assertIn(action.action_type, [a.action_type for a in legal_actions])


if __name__ == "__main__":
    unittest.main()
