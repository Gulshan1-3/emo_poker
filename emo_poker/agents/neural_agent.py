"""Deep Neural Network Poker Agent with optional Affective Conditioning."""

from typing import List, Optional, Union
import torch

from emo_poker.affective.regulator import EmotionRegulator, RegulationReport
from emo_poker.affective.state import AffectiveState
from emo_poker.affective.triggers import TriggerDetector
from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame
from emo_poker.neural.encoding import StateEncoder
from emo_poker.neural.network import AffectiveActorCriticNetwork


class NeuralPokerAgent(BasePokerAgent):
    """Poker Agent powered by a PyTorch Actor-Critic policy conditioned on affective state."""

    def __init__(
        self,
        name: str = "Neural_Emo_Agent",
        player_id: int = 0,
        network: Optional[AffectiveActorCriticNetwork] = None,
        use_affective_conditioning: bool = True,
        use_regulation: bool = True,
        deterministic: bool = False,
    ):
        super().__init__(name=name, player_id=player_id)
        self.network = network or AffectiveActorCriticNetwork()
        self.use_affective_conditioning = use_affective_conditioning
        self.use_regulation = use_regulation
        self.deterministic = deterministic

        # System 2 Affective Controller
        self.state = AffectiveState(tilt=0.0, composure=0.85)
        self.trigger_detector = TriggerDetector()
        self.regulator = EmotionRegulator(tilt_activation_threshold=0.38)
        self.regulation_event_count: int = 0
        self.last_regulation_report: Optional[RegulationReport] = None

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        # Encode state with or without affective vector
        aff_state = self.state if self.use_affective_conditioning else None
        state_tensor = StateEncoder.encode(game, self.player_id, aff_state)
        mask_tensor = StateEncoder.get_action_mask(game, self.player_id)

        discrete_idx, _, _ = self.network.select_action(
            state_tensor, mask_tensor, deterministic=self.deterministic
        )
        engine_act = StateEncoder.discrete_action_to_engine_action(discrete_idx, game, self.player_id)
        return engine_act

    def observe_hand_result(self, summary: HandSummary) -> None:
        """Update internal affective state and execute pro regulation if enabled."""
        if not self.use_affective_conditioning:
            return

        triggers = self.trigger_detector.evaluate_hand_for_player(self.player_id, summary)
        self.trigger_detector.apply_triggers_to_state(self.state, triggers)

        if self.use_regulation and self.regulator.should_regulate(self.state):
            self.last_regulation_report = self.regulator.regulate(self.state)
            self.regulation_event_count += 1

    def reset(self) -> None:
        self.state = AffectiveState(tilt=0.0, composure=0.85)
        self.trigger_detector = TriggerDetector()
        self.regulator = EmotionRegulator(tilt_activation_threshold=0.38)
        self.regulation_event_count = 0
        self.last_regulation_report = None
