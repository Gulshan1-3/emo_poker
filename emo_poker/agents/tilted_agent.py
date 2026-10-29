"""Unregulated Emotional Poker Agent (vulnerable to Tilt)."""

import random
from typing import List, Optional

from emo_poker.affective.prospect_theory import ProspectTheoryEvaluator
from emo_poker.affective.state import AffectiveState
from emo_poker.affective.triggers import TriggerDetector
from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.evaluator import calculate_equity_monte_carlo
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame


class TiltedAgent(BasePokerAgent):
    """An agent with emotional reactivity but lacking professional regulation mechanisms."""

    def __init__(
        self,
        name: str = "Tilted_Unregulated",
        player_id: int = 0,
        rng: Optional[random.Random] = None,
    ):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()
        self.state = AffectiveState(tilt=0.0, composure=0.7)
        self.trigger_detector = TriggerDetector()

    def observe_hand_result(self, summary: HandSummary) -> None:
        """Detect bad beats and coolers, updating affective state without regulation."""
        triggers = self.trigger_detector.evaluate_hand_for_player(self.player_id, summary)
        self.trigger_detector.apply_triggers_to_state(self.state, triggers)

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr_player = game.players[self.player_id]
        equity, _, _ = calculate_equity_monte_carlo(
            hole_cards=curr_player.hole_cards,
            board=game.board,
            num_simulations=150,
            rng=self.rng,
        )

        call_cost = game.current_high_bet - curr_player.current_bet
        pot = game.pot
        tilted = self.state.is_tilted(threshold=0.38)
        tilt_lvl = self.state.tilt

        has_check = any(a.action_type == ActionType.CHECK for a in legal_actions)
        has_call = any(a.action_type == ActionType.CALL for a in legal_actions)
        bet_action = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        raise_action = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)
        all_in_action = next((a for a in legal_actions if a.action_type == ActionType.ALL_IN), None)

        roll = self.rng.random()

        # Under heavy tilt: erratic high-variance actions
        if tilted:
            # Desperation bluff-shove impulse
            if all_in_action and roll < (0.25 * tilt_lvl):
                return all_in_action

            # Inflated aggression with weak hands
            if has_check and bet_action and roll < (0.35 + 0.45 * tilt_lvl):
                return bet_action

            # Inability to fold facing bets (Desperation Calling)
            if has_call and roll < (0.40 + 0.40 * tilt_lvl):
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

        # Baseline play when not heavily tilted
        if has_check:
            if equity >= 0.65 and bet_action:
                return bet_action
            if equity < 0.35 and bet_action and roll < 0.20:
                return bet_action
            return Action(ActionType.CHECK)

        if has_call:
            pot_odds = call_cost / (pot + call_cost) if (pot + call_cost) > 0 else 0.5
            if equity >= 0.70:
                return raise_action or next(a for a in legal_actions if a.action_type == ActionType.CALL)
            if equity >= pot_odds:
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)
            fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            return fold_action or legal_actions[0]

        return legal_actions[0]

    def reset(self) -> None:
        self.state = AffectiveState(tilt=0.0, composure=0.7)
        self.trigger_detector = TriggerDetector()
