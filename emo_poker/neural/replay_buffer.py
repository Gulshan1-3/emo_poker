"""Experience Replay and Trajectory Buffers for Actor-Critic Poker Training."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch


@dataclass
class Transition:
    state: torch.Tensor
    action: int
    action_mask: torch.Tensor
    reward: float
    next_state: Optional[torch.Tensor]
    done: bool
    log_prob: float
    value: float


class TrajectoryBuffer:
    """Stores transitions for a single player within an episode and computes discounted returns."""

    def __init__(self, gamma: float = 0.99):
        self.gamma = gamma
        self.transitions: List[Transition] = []

    def add(
        self,
        state: torch.Tensor,
        action: int,
        action_mask: torch.Tensor,
        reward: float,
        next_state: Optional[torch.Tensor],
        done: bool,
        log_prob: float,
        value: float,
    ) -> None:
        self.transitions.append(
            Transition(
                state=state,
                action=action,
                action_mask=action_mask,
                reward=reward,
                next_state=next_state,
                done=done,
                log_prob=log_prob,
                value=value,
            )
        )

    def compute_returns_and_advantages(self) -> List[Tuple]:
        """Compute discounted Monte Carlo returns and advantages (Return - Value)."""
        returns = []
        discounted = 0.0

        # Traverse backwards from terminal state
        for trans in reversed(self.transitions):
            discounted = trans.reward + (self.gamma * discounted * (not trans.done))
            returns.insert(0, discounted)

        processed = []
        for trans, ret in zip(self.transitions, returns):
            advantage = ret - trans.value
            processed.append({
                "state": trans.state,
                "action": trans.action,
                "action_mask": trans.action_mask,
                "return": ret,
                "advantage": advantage,
                "log_prob": trans.log_prob,
                "value": trans.value,
            })

        return processed

    def clear(self) -> None:
        self.transitions = []


class BatchBuffer:
    """Aggregates transitions across multiple hands into stacked training tensors."""

    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        self.buffer: List[Dict] = []

    def add_trajectory(self, trajectory: List[Dict]) -> None:
        self.buffer.extend(trajectory)
        if len(self.buffer) > self.capacity:
            self.buffer = self.buffer[-self.capacity :]

    def sample_batch(self, batch_size: int = 64) -> Optional[Dict[str, torch.Tensor]]:
        if len(self.buffer) < batch_size:
            return None

        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        states = torch.stack([b["state"] for b in batch])
        actions = torch.tensor([b["action"] for b in batch], dtype=torch.long)
        action_masks = torch.stack([b["action_mask"] for b in batch])
        returns = torch.tensor([b["return"] for b in batch], dtype=torch.float32)
        advantages = torch.tensor([b["advantage"] for b in batch], dtype=torch.float32)
        old_log_probs = torch.tensor([b["log_prob"] for b in batch], dtype=torch.float32)

        # Normalize advantages
        if advantages.std() > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return {
            "states": states,
            "actions": actions,
            "action_masks": action_masks,
            "returns": returns,
            "advantages": advantages,
            "old_log_probs": old_log_probs,
        }

    def __len__(self) -> int:
        return len(self.buffer)

    def clear(self) -> None:
        self.buffer = []
