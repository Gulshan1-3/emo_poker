"""Affective state vector representation and transition dynamics."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from emo_poker.extractor.ontology import TiltType


@dataclass
class AffectiveState:
    """Continuous 4-dimensional psychological state vector.
    
    Attributes:
        tilt: Float in [0.0, 1.0], representing frustration, anger, or impulsivity.
        composure: Float in [0.0, 1.0], representing emotional resilience & discipline.
        risk_sensitivity: Float in [0.0, 1.0], loss-aversion / risk tolerance factor.
                          0.5 is neutral/rational, <0.5 is hyper-risk-averse (fear tilt),
                          >0.5 is reckless/gambling (desperation tilt).
        fatigue: Float in [0.0, 1.0], cognitive weariness from session duration.
        active_tilt_type: Active psychological tilt profile from Jared Tendler's taxonomy.
    """
    tilt: float = 0.0
    composure: float = 0.8
    risk_sensitivity: float = 0.5
    fatigue: float = 0.0
    active_tilt_type: TiltType = TiltType.NONE

    def get_vector(self) -> Tuple[float, float, float, float]:
        """Return the state vector as (T, C, R, F)."""
        return (self.tilt, self.composure, self.risk_sensitivity, self.fatigue)

    def is_tilted(self, threshold: float = 0.45) -> bool:
        """Check if agent is currently in an active tilt state."""
        return self.tilt >= threshold

    def natural_decay(self, rate: float = 0.05) -> None:
        """Passive emotional recovery and fatigue accumulation between hands."""
        # Tilt naturally decays towards 0 if no new triggers occur
        self.tilt = max(0.0, self.tilt - rate)
        # Composure slowly recovers towards baseline
        self.composure = min(1.0, self.composure + rate * 0.5)
        # Risk sensitivity drifts back towards 0.5
        self.risk_sensitivity += (0.5 - self.risk_sensitivity) * rate
        # Fatigue slowly creeps up
        self.fatigue = min(1.0, self.fatigue + 0.002)

        if self.tilt < 0.2:
            self.active_tilt_type = TiltType.NONE

    def clamp(self) -> None:
        """Ensure all values stay within [0, 1]."""
        self.tilt = min(max(self.tilt, 0.0), 1.0)
        self.composure = min(max(self.composure, 0.0), 1.0)
        self.risk_sensitivity = min(max(self.risk_sensitivity, 0.0), 1.0)
        self.fatigue = min(max(self.fatigue, 0.0), 1.0)
