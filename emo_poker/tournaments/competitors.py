"""Benchmark bot architectures that compete in OpenPoker.ai and computer poker tournaments."""

import random
from typing import Dict, List, Optional

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.evaluator import calculate_equity_monte_carlo
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame, Street


class DeepCFRGTOBot(BasePokerAgent):
    """Approximation of an unexploitable Counterfactual Regret Minimization (CFR) tournament bot.
    
    Implements:
    - Minimum Defense Frequency (MDF) calculations
    - Balanced 2:1 river value-to-bluff ratios
    - Neutral risk tolerance and stable bet sizing
    """

    def __init__(
        self,
        name: str = "DeepCFR_GTO_Bot",
        player_id: int = 1,
        rng: Optional[random.Random] = None,
        mc_sims: int = 100,
    ):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()
        self.mc_sims = mc_sims

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr = game.players[self.player_id]
        equity, _, _ = calculate_equity_monte_carlo(
            curr.hole_cards, game.board, num_simulations=self.mc_sims, rng=self.rng
        )

        call_cost = game.current_high_bet - curr.current_bet
        pot = game.pot

        has_check = any(a.action_type == ActionType.CHECK for a in legal_actions)
        call_act = next((a for a in legal_actions if a.action_type == ActionType.CALL), None)
        bet_act = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        raise_act = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)
        all_in_act = next((a for a in legal_actions if a.action_type == ActionType.ALL_IN), None)

        roll = self.rng.random()

        if has_check:
            # Polarized betting: Bet top value or balanced semi-bluffs
            if equity >= 0.68 and bet_act:
                return bet_act
            # 2:1 value to bluff ratio on river
            if game.street == Street.RIVER and equity < 0.28 and bet_act and roll < 0.12:
                return bet_act
            # Semi-bluff flop/turn draws
            if game.street in (Street.FLOP, Street.TURN) and 0.35 <= equity < 0.50 and bet_act and roll < 0.22:
                return bet_act
            return Action(ActionType.CHECK)

        if call_act:
            # Minimum Defense Frequency (MDF) = pot / (pot + bet)
            mdf = pot / (pot + call_cost) if (pot + call_cost) > 0 else 0.5
            pot_odds = call_cost / (pot + call_cost) if (pot + call_cost) > 0 else 0.5

            # Value raise with nuts/strong hands
            if equity >= 0.76:
                if all_in_act and roll < 0.30:
                    return all_in_act
                if raise_act:
                    return raise_act
                return call_act

            # Defend based on pot odds and MDF
            if equity >= pot_odds:
                return call_act

            # Balanced bluff raise frequency
            if equity >= 0.38 and raise_act and roll < 0.08:
                return raise_act

            fold_act = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            return fold_act or call_act

        return legal_actions[0]


class AggroIsolatorBot(BasePokerAgent):
    """Models the aggressive 3-betting bot archetype common on OpenPoker.ai leaderboards.
    
    Features:
    - High VPIP and high PFR
    - Continuous aggression (triple barrel bluffs)
    - Puts opponents to tough all-in decisions
    """

    def __init__(
        self,
        name: str = "Aggro_Isolator_Bot",
        player_id: int = 1,
        rng: Optional[random.Random] = None,
        mc_sims: int = 75,
    ):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()
        self.mc_sims = mc_sims

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr = game.players[self.player_id]
        equity, _, _ = calculate_equity_monte_carlo(
            curr.hole_cards, game.board, num_simulations=self.mc_sims, rng=self.rng
        )

        has_check = any(a.action_type == ActionType.CHECK for a in legal_actions)
        call_act = next((a for a in legal_actions if a.action_type == ActionType.CALL), None)
        bet_act = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        raise_act = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)
        all_in_act = next((a for a in legal_actions if a.action_type == ActionType.ALL_IN), None)

        roll = self.rng.random()

        if has_check:
            # Fires continuation bets 70% of the time regardless of cards
            if bet_act and roll < 0.70:
                return bet_act
            if equity >= 0.60 and bet_act:
                return bet_act
            return Action(ActionType.CHECK)

        if call_act:
            # 3-bet raises 35% of the time
            if raise_act and roll < 0.35:
                return raise_act
            # Jam all in with high equity or semi-bluffs
            if all_in_act and roll < 0.20 and equity >= 0.45:
                return all_in_act
            if equity >= 0.30:
                return call_act

            fold_act = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            return fold_act or call_act

        return legal_actions[0]


class AdaptiveExploiterBot(BasePokerAgent):
    """Tracks opponent statistics and shifts strategies to exploit leaks."""

    def __init__(
        self,
        name: str = "Adaptive_Exploiter_Bot",
        player_id: int = 1,
        rng: Optional[random.Random] = None,
        mc_sims: int = 75,
    ):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()
        self.mc_sims = mc_sims
        self.hands_observed = 0
        self.opp_folds = 0
        self.opp_calls = 0

    def observe_hand_result(self, summary: HandSummary) -> None:
        self.hands_observed += 1
        opp_id = 1 - self.player_id
        if self.player_id in summary.winners and not summary.showdown_occurred:
            self.opp_folds += 1
        elif summary.showdown_occurred:
            self.opp_calls += 1

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr = game.players[self.player_id]
        equity, _, _ = calculate_equity_monte_carlo(
            curr.hole_cards, game.board, num_simulations=self.mc_sims, rng=self.rng
        )

        has_check = any(a.action_type == ActionType.CHECK for a in legal_actions)
        call_act = next((a for a in legal_actions if a.action_type == ActionType.CALL), None)
        bet_act = next((a for a in legal_actions if a.action_type == ActionType.BET), None)
        raise_act = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)

        opp_fold_pct = (self.opp_folds / max(1, self.hands_observed))

        # If opponent over-folds (>50% folds): aggressively steal pots with bluffs
        if opp_fold_pct > 0.50:
            if has_check and bet_act:
                return bet_act
            if raise_act and self.rng.random() < 0.40:
                return raise_act

        # If opponent rarely folds: play strict value
        if has_check:
            if equity >= 0.65 and bet_act:
                return bet_act
            return Action(ActionType.CHECK)

        if call_act:
            if equity >= 0.55:
                return call_act
            fold_act = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            return fold_act or legal_actions[0]

        return legal_actions[0]

    def reset(self) -> None:
        self.hands_observed = 0
        self.opp_folds = 0
        self.opp_calls = 0
