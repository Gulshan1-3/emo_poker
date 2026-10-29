"""PyTorch Actor-Critic Neural Policy conditioned on [InfoSet, e_t]."""

from pathlib import Path
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from emo_poker.neural.encoding import FEATURE_DIM, NUM_ACTIONS


class AffectiveActorCriticNetwork(nn.Module):
    """Deep Actor-Critic architecture conditioning on poker state and affective vector."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 128,
        num_actions: int = NUM_ACTIONS,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

        # Shared feature representation trunk
        self.shared_trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Actor head: Outputs raw action logits
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )

        # Critic head: Outputs scalar state-value V(s, e_t)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass computing masked action probabilities and state value.
        
        Args:
            x: Tensor of shape [batch_size, input_dim] or [input_dim]
            action_mask: Boolean tensor of same batch shape indicating legal actions
            
        Returns:
            Tuple of (action_probs, state_value)
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
            if action_mask is not None and action_mask.dim() == 1:
                action_mask = action_mask.unsqueeze(0)

        features = self.shared_trunk(x)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)

        # Apply action masking for illegal actions
        if action_mask is not None:
            # Mask illegal actions with large negative value
            masked_logits = logits.masked_fill(~action_mask, -1e9)
            action_probs = F.softmax(masked_logits, dim=-1)
        else:
            action_probs = F.softmax(logits, dim=-1)

        return action_probs, value

    def select_action(
        self,
        x: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """Select discrete action index, log-probability, and state value for single observation."""
        self.eval()
        with torch.no_grad():
            action_probs, value = self.forward(x, action_mask)
            action_probs = action_probs.squeeze(0)
            value = value.squeeze(0)

            # Prevent NaN or zero sum
            if torch.isnan(action_probs).any() or action_probs.sum() == 0:
                # Fallback to uniform distribution over legal actions
                legal_indices = torch.nonzero(action_mask).squeeze(-1)
                action_idx = int(legal_indices[0].item())
                log_prob = torch.tensor(0.0)
                return action_idx, log_prob, value

            if deterministic:
                action_idx = int(torch.argmax(action_probs).item())
                log_prob = torch.log(action_probs[action_idx] + 1e-9)
            else:
                dist = torch.distributions.Categorical(action_probs)
                sampled_action = dist.sample()
                action_idx = int(sampled_action.item())
                log_prob = dist.log_prob(sampled_action)

        return action_idx, log_prob, value

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        """Save model weights to file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), p)

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """Load model weights from file."""
        p = Path(path)
        if p.exists():
            self.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        else:
            raise FileNotFoundError(f"Model checkpoint not found: {p}")
