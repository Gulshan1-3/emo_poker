"""Kahneman-Tversky Prospect Theory and Subjective Utility Warping."""

from dataclasses import dataclass
from typing import Tuple

from emo_poker.affective.state import AffectiveState


@dataclass
class UtilityParams:
    alpha: float      # Curvature for gains (>0; 1.0 is linear)
    beta: float       # Curvature for losses (>0; 1.0 is linear)
    loss_aversion: float  # Lambda (λ): weight of losses vs gains (>1 is loss averse)


class ProspectTheoryEvaluator:
    """Calculates subjective utility of chip outcomes based on affective state."""

    @staticmethod
    def get_params_for_state(state: AffectiveState) -> UtilityParams:
        """Derive behavioral utility parameters from internal psychological state."""
        # Baseline rational player: linear EV
        if not state.is_tilted() and state.composure >= 0.7:
            return UtilityParams(alpha=1.0, beta=1.0, loss_aversion=1.0)

        # In tilted states:
        # High risk_sensitivity (>0.5) indicates desperation/loss-chasing (risk-seeking in loss domain)
        if state.risk_sensitivity > 0.55:
            # Desperation tilt: pain of additional loss is discounted (beta > 1 or lambda drops)
            # Seeking high-variance gambles to get even
            tilt_mag = state.tilt
            lambda_val = max(0.6, 1.0 - 0.5 * tilt_mag)
            beta_val = 1.0 + 0.3 * tilt_mag
            return UtilityParams(alpha=0.9, beta=beta_val, loss_aversion=lambda_val)

        # Low risk_sensitivity (<0.45) indicates fear / shell-shocked tilt
        elif state.risk_sensitivity < 0.45:
            # Fear tilt: hyper-loss-averse, folding too much
            tilt_mag = state.tilt
            lambda_val = 1.0 + 2.0 * tilt_mag
            return UtilityParams(alpha=1.0, beta=0.8, loss_aversion=lambda_val)

        return UtilityParams(alpha=1.0, beta=1.0, loss_aversion=1.0)

    @classmethod
    def evaluate_subjective_value(cls, outcome_chips: float, params: UtilityParams) -> float:
        """Calculate subjective utility U(x) for a chip gain or loss."""
        if outcome_chips >= 0:
            return outcome_chips ** params.alpha
        else:
            return -params.loss_aversion * (abs(outcome_chips) ** params.beta)
