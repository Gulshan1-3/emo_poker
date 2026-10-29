"""Archetype opponent agents for benchmarking and validation."""

import random
from typing import List, Optional

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.evaluator import calculate_equity_monte_carlo
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame


class CallingStationAgent(BasePokerAgent):
    """Passive recreational archetype: rarely raises, hates folding, calls down wide."""

    def __init__(self, name: str = "Calling_Station", player_id: int = 1, rng: Optional[random.Random] = None):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        # Prefer check if free
        for a in legal_actions:
            if a.action_type == ActionType.CHECK:
                return a
        # Prefer call over fold unless call cost is absurd
        call_action = next((a for a in legal_actions if a.action_type == ActionType.CALL), None)
        if call_action:
            # 85% of time call, 15% fold to massive shoves
            if self.rng.random() < 0.85:
                return call_action
        fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
        return fold_action or legal_actions[0]


class RockAgent(BasePokerAgent):
    """Tight-Passive archetype: only plays premium cards, folds readily to pressure."""

    def __init__(self, name: str = "The_Rock", player_id: int = 1, rng: Optional[random.Random] = None):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr = game.players[self.player_id]
        equity, _, _ = calculate_equity_monte_carlo(
            curr.hole_cards, game.board, num_simulations=150, rng=self.rng
        )

        has_check = any(a.action_type == ActionType.CHECK for a in legal_actions)
        call_action = next((a for a in legal_actions if a.action_type == ActionType.CALL), None)
        bet_action = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)

        if has_check:
            # Only bet with monster equity
            if equity >= 0.75 and bet_action:
                return bet_action
            return Action(ActionType.CHECK)

        if call_action:
            # Rock only calls with solid equity (>= 60%)
            if equity >= 0.60:
                return call_action
            return fold_action or call_action

        return legal_actions[0]


class ManiacAgent(BasePokerAgent):
    """Hyper-aggressive archetype: bets, raises, and shoves indiscriminately."""

    def __init__(self, name: str = "The_Maniac", player_id: int = 1, rng: Optional[random.Random] = None):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        all_in = next((a for a in legal_actions if a.action_type == ActionType.ALL_IN), None)
        raise_action = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)
        bet_action = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        call_action = next((a for a in legal_actions if a.action_type == ActionType.CALL), None)

        # 30% chance to shove, 40% raise/bet, 30% call
        roll = self.rng.random()
        if roll < 0.30 and all_in:
            return all_in
        if raise_action:
            return raise_action
        if bet_action:
            return bet_action
        if call_action:
            return call_action
        return legal_actions[0]
