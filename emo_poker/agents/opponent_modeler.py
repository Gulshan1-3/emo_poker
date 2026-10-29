"""Composite Tilt Indicator (CTI) and Predatory Opponent Exploitation Agent."""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from emo_poker.agents.base import BasePokerAgent
from emo_poker.affective.regulator import EmotionRegulator
from emo_poker.affective.state import AffectiveState
from emo_poker.affective.triggers import TriggerDetector
from emo_poker.engine.card import Card
from emo_poker.engine.evaluator import calculate_equity_monte_carlo, calculate_equity_multiway
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame, Street
from emo_poker.engine.ranges import is_hand_in_position_range


def is_dry_board(board: Sequence[Card]) -> bool:
    """Detect dry/uncoordinated board texture (rainbow, low connectivity, paired)."""
    if len(board) < 3:
        return True
    suits = [c.suit for c in board]
    has_flush_draw = any(suits.count(s) >= 2 for s in set(suits))
    ranks = sorted([c.rank.value for c in board])
    has_straight_draw = any(abs(ranks[i + 1] - ranks[i]) <= 2 for i in range(len(ranks) - 1))
    return not (has_flush_draw and has_straight_draw)


def is_wet_board(board: Sequence[Card]) -> bool:
    """Detect wet/coordinated board texture with flush and straight draws."""
    return not is_dry_board(board)


@dataclass
class OpponentTelemetry:
    """Tracks empirical playing frequencies and tilt signals of an opponent."""
    hands_observed: int = 0
    hands_vpip: int = 0          # Voluntarily Put In Pot
    hands_pfr: int = 0           # Pre-Flop Raise
    total_bets_raises: int = 0
    total_calls: int = 0
    recent_drawdown_bb: float = 0.0
    recent_bad_beats: int = 0
    tilt_probability: float = 0.0 # Composite Tilt Indicator (0.0 to 1.0)


class CompositeTiltDetector:
    """Estimates the probability that the opponent is currently on Tilt."""

    def __init__(self, big_blind: int = 10):
        self.big_blind = big_blind
        self.history: List[OpponentTelemetry] = []

    def update(self, opp_id: int, summary: HandSummary, telemetry: OpponentTelemetry) -> float:
        telemetry.hands_observed += 1

        # Check VPIP/PFR preflop
        preflop_actions = [
            action for street, pid, action in summary.action_history
            if street == Street.PREFLOP and pid == opp_id
        ]
        has_vpip = any(a.action_type in (ActionType.CALL, ActionType.BET, ActionType.RAISE, ActionType.ALL_IN) for a in preflop_actions)
        has_pfr = any(a.action_type in (ActionType.RAISE, ActionType.ALL_IN) for a in preflop_actions)

        if has_vpip:
            telemetry.hands_vpip += 1
        if has_pfr:
            telemetry.hands_pfr += 1

        # Count total aggression
        for _, pid, action in summary.action_history:
            if pid == opp_id:
                if action.action_type in (ActionType.BET, ActionType.RAISE, ActionType.ALL_IN):
                    telemetry.total_bets_raises += 1
                elif action.action_type == ActionType.CALL:
                    telemetry.total_calls += 1

        # Check if opponent lost chips in this hand
        opp_delta = summary.chip_deltas.get(opp_id, 0)
        opp_delta_bb = opp_delta / self.big_blind

        if opp_delta < 0:
            telemetry.recent_drawdown_bb += abs(opp_delta_bb)
            # Check for bad beat suffered by opponent
            if summary.equity_snapshots:
                for snap in summary.equity_snapshots:
                    eq = snap.p1_equity if opp_id == 1 else snap.p0_equity
                    if snap.street in (Street.FLOP, Street.TURN) and eq >= 0.72:
                        telemetry.recent_bad_beats += 1
                        break
        else:
            # Win slightly cools down drawdown
            telemetry.recent_drawdown_bb = max(0.0, telemetry.recent_drawdown_bb - opp_delta_bb * 0.5)

        # Calculate Composite Tilt Indicator (CTI)
        # Factors: Recent drawdown, bad beats, elevated VPIP / aggression
        drawdown_score = min(1.0, telemetry.recent_drawdown_bb / 80.0)
        bad_beat_score = min(1.0, telemetry.recent_bad_beats * 0.45)

        cti = (0.5 * drawdown_score) + (0.5 * bad_beat_score)
        telemetry.tilt_probability = min(1.0, max(0.0, cti))
        return telemetry.tilt_probability


class FullEmoPokerAgent(BasePokerAgent):
    """The Complete Agent: Self-Regulated against Tilt + Predatory Exploitation of Opponent Tilt."""

    def __init__(
        self,
        name: str = "Full_Emo_Predator",
        player_id: int = 0,
        rng: Optional[random.Random] = None,
        mc_sims: int = 100,
    ):
        super().__init__(name=name, player_id=player_id)
        self.rng = rng or random.Random()
        self.mc_sims = mc_sims
        # Self-regulation modules
        self.state = AffectiveState(tilt=0.0, composure=0.9)
        self.trigger_detector = TriggerDetector()
        self.regulator = EmotionRegulator()
        self.range_consolidated: bool = False

        # Opponent modeling modules
        self.opp_telemetry = OpponentTelemetry()
        self.cti_detector = CompositeTiltDetector()
        self.opponent_tilted: bool = False
        self.current_position: str = "BTN"
        self.current_num_opponents: int = 1

    def observe_hand_result(self, summary: HandSummary) -> None:
        opp_id = 1 - self.player_id

        # 1. Self-regulation update
        triggers = self.trigger_detector.evaluate_hand_for_player(self.player_id, summary)
        self.trigger_detector.apply_triggers_to_state(self.state, triggers)
        if self.regulator.should_regulate(self.state):
            self.regulator.regulate(self.state)
            self.range_consolidated = True
        else:
            self.range_consolidated = False

        # 2. Opponent tilt update via Composite Tilt Indicator
        tilt_prob = self.cti_detector.update(opp_id, summary, self.opp_telemetry)
        self.opponent_tilted = (tilt_prob >= 0.45)

    def select_action(
        self,
        game: PokerGame,
        legal_actions: List[Action],
        num_opponents: Optional[int] = None,
        position: Optional[str] = None,
    ) -> Action:
        if not legal_actions:
            return Action(ActionType.CHECK)
        if len(legal_actions) == 1:
            return legal_actions[0]

        curr_player = game.players[self.player_id]
        n_opp = num_opponents if num_opponents is not None else self.current_num_opponents
        pos = position if position is not None else self.current_position

        # 1. Multi-way vs Heads-up Equity Calculation
        if n_opp > 1:
            raw_equity, _, _ = calculate_equity_multiway(
                hole_cards=curr_player.hole_cards,
                board=game.board,
                num_opponents=n_opp,
                num_simulations=self.mc_sims,
                rng=self.rng,
            )
            # Normalize equity relative to heads-up scale (average hand has 1/(N+1) equity)
            equity = min(1.0, raw_equity * (n_opp + 1) / 2.0)
        else:
            equity, _, _ = calculate_equity_monte_carlo(
                hole_cards=curr_player.hole_cards,
                board=game.board,
                num_simulations=self.mc_sims,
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

        # 2. Preflop Positional GTO Range Enforcement
        is_preflop = len(game.board) == 0
        if is_preflop and len(curr_player.hole_cards) == 2:
            in_range = is_hand_in_position_range(curr_player.hole_cards, pos)
            # Unopened pot: open-raise if in range
            if has_check and in_range and bet_action:
                return bet_action
            # Facing a raise: fold out-of-range trash
            if has_call and not in_range and call_cost > game.big_blind:
                fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
                if fold_action:
                    return fold_action

        # ========================================================
        # MODE A: Predatory Exploitation (Opponent is on Tilt)
        # ========================================================
        if self.opponent_tilted:
            # Rule 1: Zero bluffs. Tilted opponents never fold.
            if has_check:
                if equity >= 0.60 and bet_action:
                    return bet_action
                if equity >= 0.85 and all_in_action:
                    return all_in_action
                return Action(ActionType.CHECK)

            if has_call:
                # Rule 2: Bluff-catch wider against tilted opponents
                pot_odds = call_cost / (pot + call_cost) if (pot + call_cost) > 0 else 0.5
                bluff_catch_threshold = max(pot_odds * 0.85, 0.42)

                if equity >= 0.72:
                    return raise_action or next(a for a in legal_actions if a.action_type == ActionType.CALL)
                if equity >= bluff_catch_threshold:
                    return next(a for a in legal_actions if a.action_type == ActionType.CALL)

                fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
                return fold_action or legal_actions[0]

        # ========================================================
        # MODE B: Balanced Self-Regulated GTO Baseline
        # ========================================================
        bluff_freq = 0.05 if self.range_consolidated else 0.18

        if has_check:
            if equity >= 0.65 and bet_action:
                return bet_action
            if equity >= 0.88 and all_in_action and roll < 0.35:
                return all_in_action
            if equity < 0.35 and bet_action and roll < bluff_freq:
                return bet_action
            return Action(ActionType.CHECK)

        if has_call:
            pot_odds = call_cost / (pot + call_cost) if (pot + call_cost) > 0 else 0.5
            if equity >= 0.78:
                return raise_action or next(a for a in legal_actions if a.action_type == ActionType.CALL)
            if equity >= 0.62:
                return raise_action if (raise_action and roll < 0.35) else next(a for a in legal_actions if a.action_type == ActionType.CALL)
            if equity >= pot_odds:
                return next(a for a in legal_actions if a.action_type == ActionType.CALL)

            fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            return fold_action or legal_actions[0]

        return legal_actions[0]


    def reset(self) -> None:
        self.state = AffectiveState(tilt=0.0, composure=0.9)
        self.trigger_detector = TriggerDetector()
        self.regulator = EmotionRegulator()
        self.opp_telemetry = OpponentTelemetry()
        self.cti_detector = CompositeTiltDetector()
        self.opponent_tilted = False
