"""Self-Play Advantage Actor-Critic (A2C) Trainer for Poker Neural Policy."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from emo_poker.affective.state import AffectiveState
from emo_poker.affective.triggers import TriggerDetector
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame
from emo_poker.neural.encoding import StateEncoder
from emo_poker.neural.network import AffectiveActorCriticNetwork
from emo_poker.neural.replay_buffer import BatchBuffer, TrajectoryBuffer


class SelfPlayA2CTrainer:
    """Trains the neural policy through self-play and Advantage Actor-Critic updates."""

    def __init__(
        self,
        network: Optional[AffectiveActorCriticNetwork] = None,
        lr: float = 0.001,
        gamma: float = 0.99,
        entropy_coeff: float = 0.02,
        value_coeff: float = 0.5,
        max_grad_norm: float = 1.0,
    ):
        self.network = network or AffectiveActorCriticNetwork()
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)
        self.gamma = gamma
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.max_grad_norm = max_grad_norm
        self.batch_buffer = BatchBuffer(capacity=2048)

    def update_parameters(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform one gradient update step using a mini-batch of transitions."""
        self.network.train()
        states = batch["states"]
        actions = batch["actions"]
        action_masks = batch["action_masks"]
        returns = batch["returns"]
        advantages = batch["advantages"]

        # Forward pass on batch
        action_probs, values = self.network(states, action_masks)

        # 1. Policy Loss: - log(pi(a|s)) * Advantage
        dist = torch.distributions.Categorical(action_probs + 1e-9)
        log_probs = dist.log_prob(actions)
        policy_loss = -(log_probs * advantages).mean()

        # 2. Value Loss: MSE between critic estimate and actual return
        value_loss = F.mse_loss(values, returns)

        # 3. Entropy bonus for exploration
        entropy = dist.entropy().mean()

        # Total Loss
        total_loss = policy_loss + (self.value_coeff * value_loss) - (self.entropy_coeff * entropy)

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return {
            "total_loss": float(total_loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
        }

    def train_session(
        self,
        num_hands: int = 500,
        batch_size: int = 32,
        checkpoint_path: Optional[str] = None,
        verbose: bool = True,
    ) -> List[Dict[str, float]]:
        """Run self-play simulation and train network weights over num_hands."""
        loss_history: List[Dict[str, float]] = []
        game = PokerGame(starting_stacks=(1000, 1000), small_blind=5, big_blind=10)

        # Player affective states
        states = [AffectiveState(tilt=0.0, composure=0.85), AffectiveState(tilt=0.0, composure=0.85)]
        trigger_detectors = [TriggerDetector(), TriggerDetector()]

        if verbose:
            print(f"Starting self-play training session ({num_hands} hands, batch_size={batch_size})...")

        for hand_idx in range(1, num_hands + 1):
            # Rebuy if depleted
            for p in game.players:
                if p.stack < 200:
                    p.stack = 1000

            game.start_new_hand()
            traj_buffers = [TrajectoryBuffer(gamma=self.gamma), TrajectoryBuffer(gamma=self.gamma)]

            while not game.is_hand_over():
                pid = game.current_player_idx
                legal_actions = game.get_legal_actions()
                if not legal_actions:
                    break

                # Encode current state including affective vector
                state_tensor = StateEncoder.encode(game, pid, states[pid])
                mask_tensor = StateEncoder.get_action_mask(game, pid)

                # Select action via neural network
                discrete_act, log_prob, value = self.network.select_action(state_tensor, mask_tensor)
                engine_act = StateEncoder.discrete_action_to_engine_action(discrete_act, game, pid)

                # Save intermediate transition (reward will be filled at hand completion)
                traj_buffers[pid].add(
                    state=state_tensor,
                    action=discrete_act,
                    action_mask=mask_tensor,
                    reward=0.0,
                    next_state=None,
                    done=False,
                    log_prob=float(log_prob.item()) if hasattr(log_prob, "item") else float(log_prob),
                    value=float(value.item()) if hasattr(value, "item") else float(value),
                )

                summary = game.step(engine_act)

            # Hand finalized: record terminal chip rewards
            for pid in (0, 1):
                chip_delta = summary.chip_deltas.get(pid, 0)
                reward = chip_delta / 100.0  # Normalized chip delta reward

                # Assign terminal reward to final step of trajectory
                if traj_buffers[pid].transitions:
                    traj_buffers[pid].transitions[-1].reward = reward
                    traj_buffers[pid].transitions[-1].done = True

                # Process returns and add to batch buffer
                processed = traj_buffers[pid].compute_returns_and_advantages()
                self.batch_buffer.add_trajectory(processed)

                # Update affective state and detect triggers
                trigs = trigger_detectors[pid].evaluate_hand_for_player(pid, summary)
                trigger_detectors[pid].apply_triggers_to_state(states[pid], trigs)

            # Perform gradient update if enough transitions collected
            if len(self.batch_buffer) >= batch_size:
                batch = self.batch_buffer.sample_batch(batch_size)
                if batch is not None:
                    metrics = self.update_parameters(batch)
                    loss_history.append(metrics)

            if verbose and (hand_idx % 100 == 0 or hand_idx == num_hands):
                latest_loss = loss_history[-1] if loss_history else {}
                p_loss = latest_loss.get("policy_loss", 0.0)
                v_loss = latest_loss.get("value_loss", 0.0)
                print(f"  Hand {hand_idx}/{num_hands} | Buffer: {len(self.batch_buffer)} | Policy Loss: {p_loss:.3f} | Value Loss: {v_loss:.3f}")

        if checkpoint_path:
            self.network.save_checkpoint(checkpoint_path)
            if verbose:
                print(f"Saved trained neural model to: {checkpoint_path}")

        return loss_history
