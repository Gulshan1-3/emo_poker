"""Emotion Regulation Engine derived from professional player interviews.

Implements James Gross's Process Model of Emotion Regulation:
- Cognitive Reappraisal: Re-anchoring to Expected Value rather than chip loss.
- Attentional Deployment: Focusing on opponent ranges instead of ego.
- Response Modulation: Slowing down, pruning high-variance bluffs.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from emo_poker.affective.state import AffectiveState
from emo_poker.extractor.ontology import RegulationStrategy, TiltType


@dataclass
class RegulationReport:
    applied: bool
    strategy: RegulationStrategy
    tilt_before: float
    tilt_after: float
    composure_recovered: float
    mental_dialogue: str
    tactical_modifier: str


class EmotionRegulator:
    """Intervenes when an agent's internal tilt exceeds threshold, stabilizing decision-making."""

    def __init__(
        self,
        tilt_activation_threshold: float = 0.40,
        quench_factor: float = 0.45,
        reappraisal_bonus: float = 0.35,
    ):
        self.tilt_activation_threshold = tilt_activation_threshold
        self.quench_factor = quench_factor
        self.reappraisal_bonus = reappraisal_bonus
        self.regulation_history: List[RegulationReport] = []

    def should_regulate(self, state: AffectiveState) -> bool:
        """Determine if affective state has degraded to the point where regulation is required."""
        return state.tilt >= self.tilt_activation_threshold

    def regulate(self, state: AffectiveState) -> RegulationReport:
        """Apply interview-derived cognitive regulation operators to the affective state."""
        tilt_before = state.tilt
        if not self.should_regulate(state):
            return RegulationReport(
                applied=False,
                strategy=RegulationStrategy.NONE,
                tilt_before=tilt_before,
                tilt_after=tilt_before,
                composure_recovered=0.0,
                mental_dialogue="Mind is calm. Decisions aligned with mathematical EV.",
                tactical_modifier="Standard mixed-strategy baseline.",
            )

        tilt_type = state.active_tilt_type

        # Select strategy and interview self-talk based on active tilt profile
        if tilt_type in (TiltType.INJUSTICE, TiltType.RUN_BAD):
            # Cognitive Reappraisal (Galfond / Holz rule)
            strategy = RegulationStrategy.COGNITIVE_REAPPRAISAL
            dialogue = (
                "Reappraisal: 'Variance is not personal. Winning this spot 80% of the time "
                "means losing 20%. The decision was +EV; short-term chips are just scorekeeping.'"
            )
            tactical = "Range consolidation: Pruning marginal bottom-of-range bluff shoves."
            # Quench tilt aggressively and restore composure
            state.tilt *= self.quench_factor
            state.composure = min(1.0, state.composure + self.reappraisal_bonus)
            state.risk_sensitivity = 0.5 + (state.risk_sensitivity - 0.5) * 0.3

        elif tilt_type in (TiltType.DESPERATION, TiltType.HATE_LOSING):
            # Response Modulation (Deliberate Pacing & Range Check)
            strategy = RegulationStrategy.RESPONSE_MODULATION
            dialogue = (
                "Response Modulation: 'Do not chase losses. Every hand is an independent event. "
                "Stack depth dictates patience, not reckless aggression.'"
            )
            tactical = "Pacing constraint: Double deliberation time, eliminate hero-calls."
            state.tilt *= (self.quench_factor + 0.1)
            state.composure = min(1.0, state.composure + self.reappraisal_bonus * 0.8)
            state.risk_sensitivity = 0.5

        elif tilt_type == TiltType.REVENGE:
            # Attentional Deployment (Focus on opponent tendencies, not personal feud)
            strategy = RegulationStrategy.ATTENTIONAL_DEPLOYMENT
            dialogue = (
                "Attentional Deployment: 'Stop targeting this player's ego. Focus entirely "
                "on their mathematical frequencies and exploit their leaks.'"
            )
            tactical = "Strict exploitative value-betting without personal grudge raises."
            state.tilt *= self.quench_factor
            state.composure = min(1.0, state.composure + self.reappraisal_bonus)
            state.risk_sensitivity = 0.5

        else:
            # General regulation
            strategy = RegulationStrategy.COGNITIVE_REAPPRAISAL
            dialogue = "Re-centering: Breathing and re-anchoring to baseline equilibrium."
            tactical = "Standard range stabilization."
            state.tilt *= self.quench_factor
            state.composure = min(1.0, state.composure + self.reappraisal_bonus)
            state.risk_sensitivity = 0.5

        state.clamp()

        report = RegulationReport(
            applied=True,
            strategy=strategy,
            tilt_before=tilt_before,
            tilt_after=state.tilt,
            composure_recovered=state.composure,
            mental_dialogue=dialogue,
            tactical_modifier=tactical,
        )
        self.regulation_history.append(report)
        return report
