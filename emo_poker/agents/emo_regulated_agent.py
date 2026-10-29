"""Emotion-Regulated Poker Agent (System 1 GTO Base + System 2 Affective Controller)."""

import random
from typing import List, Optional

from emo_poker.affective.regulator import EmotionRegulator, RegulationReport
from emo_poker.affective.state import AffectiveState
from emo_poker.affective.triggers import TriggerDetector
from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.evaluator import calculate_equity_monte_carlo
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame
from emo_poker.extractor.ontology import RegulationStrategy


class EmoRegulatedAgent(BasePokerAgent):
    """Dual-Process Poker Agent equipped with interview-derived emotion regulation."""

    def __init__(
        self,
        name: str = "Emo_Regulated_Pro",
        player_id: int = 0,
        tilt_threshold: float = 0.38,
        rng: Optional[random.Random] = None,
    ):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()
        self.state = AffectiveState(tilt=0.0, composure=0.85)
        self.trigger_detector = TriggerDetector()
        self.regulator = EmotionRegulator(tilt_activation_threshold=tilt_threshold)
        self.last_regulation_report: Optional[RegulationReport] = None
        self.regulation_event_count: int = 0
        self.range_consolidated: bool = False

    def observe_hand_result(self, summary: HandSummary) -> None:
        """Process hand events: detect triggers, update state, and apply pro regulation."""
        triggers = self.trigger_detector.evaluate_hand_for_player(self.player_id, summary)
        self.trigger_detector.apply_triggers_to_state(self.state, triggers)

        # Apply System 2 Emotion Regulation if state degraded
        if self.regulator.should_regulate(self.state):
            self.last_regulation_report = self.regulator.regulate(self.state)
            self.regulation_event_count += 1
            self.range_consolidated = True
        else:
            self.range_consolidated = False

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr_player = game.players[self.player_id]

        # If regulation was recently triggered: increase deliberation simulations
        sims = 400 if self.range_consolidated else 250
        equity, _, _ = calculate_equity_monte_carlo(
            hole_cards=curr_player.hole_cards,
            board=game.board,
            num_simulations=sims,
            rng=self.rng,
        )

        call_cost = game.current_high_bet - curr_player.current_bet
        pot = game.pot

        has_check = any(a.action_type == ActionType.CHECK for a in legal_actions)
        has_call = any(a.action_type == ActionType.CALL for a in legal_actions)
        bet_action = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        raise_action = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)
        all_in_action = next((a for a in legal_actions if a.action_type == ActionType.ALL_IN), None)

        roll = self.rng.random()

        # If Range Consolidation is active: prune marginal bluffs, stick to value & pot control
        bluff_freq = 0.05 if self.range_consolidated else 0.18

        # Facing no bet
        if has_check:
            if equity >= 0.65 and bet_action:
                return bet_action
            if equity >= 0.88 and all_in_action and roll < 0.35:
                return all_in_action
            if equity < 0.35 and bet_action and roll < bluff_freq:
                return bet_action
            return Action(ActionType.CHECK)

        # Facing a bet
        if has_call:
            pot_odds = call_cost / (pot + call_cost) if (pot + call_cost) > 0 else 0.5

            # Raise monsters
            if equity >= 0.78:
                if all_in_action and roll < 0.40:
                    return all_in_action
                if raise_action:
                    return raise_action
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

            if equity >= 0.62:
                if raise_action and roll < 0.40:
                    return raise_action
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

            # Mathematical pot odds call
            if equity >= pot_odds:
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

            # Semi-bluff only if not in range-consolidated mode
            if not self.range_consolidated and equity >= 0.38 and raise_action and roll < 0.12:
                return raise_action

            fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            return fold_action or legal_actions[0]

        return legal_actions[0]

    def reset(self) -> None:
        self.state = AffectiveState(tilt=0.0, composure=0.85)
        self.trigger_detector = TriggerDetector()
        self.regulator = EmotionRegulator()
        self.last_regulation_report = None
        self.regulation_event_count = 0
        self.range_consolidated = False
