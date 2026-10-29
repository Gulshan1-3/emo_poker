"""GTO-Heuristic Baseline Poker Agent based on pot odds and equity calculation."""

import random
from typing import List, Optional

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.evaluator import calculate_equity_monte_carlo
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame, Street


class GTOHeuristicAgent(BasePokerAgent):
    """Rational, emotionless baseline agent maximizing Expected Value via pot odds."""

    def __init__(
        self,
        name: str = "GTO_Baseline",
        player_id: int = 0,
        bluff_frequency: float = 0.18,
        mc_simulations: int = 250,
        rng: Optional[random.Random] = None,
    ):
        super().__init__(name=name, player_id=player_id)
        self.bluff_frequency = bluff_frequency
        self.mc_simulations = mc_simulations
        self.rng = rng or random.Random()

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr_player = game.players[self.player_id]
        hole_cards = curr_player.hole_cards
        board = game.board

        # Calculate equity via Monte Carlo
        equity, _, _ = calculate_equity_monte_carlo(
            hole_cards=hole_cards,
            board=board,
            num_simulations=self.mc_simulations,
            rng=self.rng,
        )

        call_cost = game.current_high_bet - curr_player.current_bet
        pot = game.pot

        has_check = any(a.action_type == ActionType.CHECK for a in legal_actions)
        has_call = any(a.action_type == ActionType.CALL for a in legal_actions)
        bet_action = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        raise_action = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)
        all_in_action = next((a for a in legal_actions if a.action_type == ActionType.ALL_IN), None)

        rand_val = self.rng.random()

        # Scenario 1: Facing no bet (Check or Bet)
        if has_check:
            # Strong hand: Value bet
            if equity >= 0.65 and bet_action:
                return bet_action
            # Monster hand on river/turn: consider All-in
            if equity >= 0.88 and all_in_action and rand_val < 0.35:
                return all_in_action
            # Bluffing frequency with weak hand
            if equity < 0.35 and bet_action and rand_val < self.bluff_frequency:
                return bet_action
            # Medium strength / pot control
            return Action(ActionType.CHECK)

        # Scenario 2: Facing a bet (Fold, Call, Raise, All-In)
        if has_call:
            pot_odds = call_cost / (pot + call_cost) if (pot + call_cost) > 0 else 0.5
            effective_threshold = pot_odds

            # Monster holding: Raise for value
            if equity >= 0.78:
                if all_in_action and rand_val < 0.40:
                    return all_in_action
                if raise_action:
                    return raise_action
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

            # Strong holding: Raise or Call
            if equity >= 0.62:
                if raise_action and rand_val < 0.45:
                    return raise_action
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

            # Profitable call by pot odds
            if equity >= effective_threshold:
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

            # Semi-bluff raise with gutshot / backdoor draws
            if equity >= 0.35 and raise_action and rand_val < (self.bluff_frequency * 0.6):
                return raise_action

            # Fold if negative expected value
            fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            if fold_action:
                return fold_action

        # Fallback to first available action
        return legal_actions[0]
