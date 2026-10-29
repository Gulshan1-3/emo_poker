"""Psychological ontology and schemas for poker emotion regulation.

Based on:
1. Jared Tendler's 7 Tilt Profiles ('The Mental Game of Poker')
2. James Gross's Process Model of Emotion Regulation
"""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class TiltType(str, Enum):
    """The 7 distinct tilt profiles identified by Jared Tendler."""
    INJUSTICE = "injustice"          # Bad beats, coolers, losing when way ahead
    HATE_LOSING = "hate_losing"      # Intolerance for standard variance or losing to weaker players
    MISTAKE = "mistake"              # Perfectionism / self-flagellation after making a sub-optimal play
    REVENGE = "revenge"              # Retaliation against a specific player targeting or bluffing you
    ENTITLEMENT = "entitlement"      # Believing superior skill entitles you to win short-term
    DESPERATION = "desperation"      # Urge to force a double-up / get even before session ends
    RUN_BAD = "run_bad"              # Compounding fatigue and paranoia from multi-session downswings
    NONE = "none"                    # Balanced, baseline composure


class RegulationStrategy(str, Enum):
    """James Gross's Process Model of Emotion Regulation strategies."""
    SITUATION_SELECTION = "situation_selection"    # Leaving table or choosing low-variance spots
    ATTENTIONAL_DEPLOYMENT = "attentional_deployment" # Shifting focus to opponent range rather than chip loss
    COGNITIVE_REAPPRAISAL = "cognitive_reappraisal"  # Re-framing variance as expected EV over sample size
    RESPONSE_MODULATION = "response_modulation"    # Deliberate breathing, slowing down action, range-tightening
    NONE = "none"                                  # Unregulated / impulsive response


@dataclass
class AffectiveEpisode:
    """Structured decision episode extracted from professional poker interviews."""
    episode_id: str
    source_player: str
    source_medium: str
    context_game_type: str
    trigger_summary: str
    tilt_type: TiltType
    arousal_level: float               # 0.0 (calm) to 1.0 (steaming)
    composure_level: float             # 0.0 (fragile) to 1.0 (unshakable)
    instinctive_impulse: str           # What the emotional brain wanted to do (e.g. shove, call)
    regulation_strategy: RegulationStrategy
    regulation_dialogue: str           # Stated mental self-talk or reappraisal rule
    executed_action: str               # The disciplined action taken after regulation
    strategic_adjustment: str          # Long-run adjustment (e.g. tightening range, slower pacing)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tilt_type"] = self.tilt_type.value
        d["regulation_strategy"] = self.regulation_strategy.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AffectiveEpisode":
        data_copy = dict(data)
        data_copy["tilt_type"] = TiltType(data_copy["tilt_type"])
        data_copy["regulation_strategy"] = RegulationStrategy(data_copy["regulation_strategy"])
        return cls(**data_copy)
