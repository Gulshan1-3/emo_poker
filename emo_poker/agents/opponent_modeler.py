"""Composite Tilt Indicator (CTI) and Predatory Opponent Exploitation Agent."""

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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


def is_danger_board(board: Sequence[Card]) -> bool:
    """Detect if board has 4-to-a-straight or 4-to-a-flush (dangerously coordinated)."""
    if len(board) < 4:
        return False
    suits = [c.suit for c in board]
    if any(suits.count(s) >= 4 for s in set(suits)):
        return True
    ranks = sorted(set(c.rank.value for c in board))
    if len(ranks) >= 4:
        for i in range(len(ranks) - 3):
            if ranks[i + 3] - ranks[i] <= 4:
                return True
        if 14 in ranks:
            wheel_ranks = sorted([1 if r == 14 else r for r in ranks])
            for i in range(len(wheel_ranks) - 3):
                if wheel_ranks[i + 3] - wheel_ranks[i] <= 4:
                    return True
    return False


def detect_draw_outs(hole_cards: Sequence[Card], board: Sequence[Card]) -> Tuple[int, bool, bool]:
    """Detect number of outs for flush and straight draws on the flop/turn.
    Returns: (outs_count, is_flush_draw, is_oesd)
    """
    if len(board) < 3 or len(hole_cards) < 2:
        return 0, False, False

    # 1. Flush Draw (4-flush with hole card contributing)
    b_suits = [c.suit for c in board]
    h_suits = [c.suit for c in hole_cards]
    all_suits = b_suits + h_suits
    is_flush_draw = False
    for s in set(all_suits):
        if all_suits.count(s) == 4 and h_suits.count(s) >= 1:
            is_flush_draw = True
            break

    # 2. Straight Draw (OESD or Gutshot with hole card contributing)
    h_ranks = [int(c.rank) for c in hole_cards]
    all_ranks = set(int(c.rank) for c in list(hole_cards) + list(board))
    ranks_with_ace_as_1 = set(all_ranks)
    if 14 in all_ranks:
        ranks_with_ace_as_1.add(1)

    is_oesd = False
    is_gutshot = False

    for low in range(2, 10):
        consec_4 = {low, low + 1, low + 2, low + 3}
        if consec_4.issubset(all_ranks):
            if any(r in consec_4 for r in h_ranks):
                is_oesd = True
                break

    if not is_oesd:
        for low in range(1, 11):
            window = set(range(low, low + 5))
            match = window.intersection(ranks_with_ace_as_1)
            if len(match) == 4 and any(r in match for r in h_ranks):
                is_gutshot = True
                break

    flush_outs = 9 if is_flush_draw else 0
    straight_outs = 8 if is_oesd else (4 if is_gutshot else 0)

    if is_flush_draw and (is_oesd or is_gutshot):
        total_outs = flush_outs + straight_outs - (2 if is_oesd else 1)
    else:
        total_outs = flush_outs + straight_outs

    return total_outs, is_flush_draw, is_oesd


@dataclass
class OpponentProfile:
    """Historical HUD telemetry profile for an opponent stored across sessions."""
    name: str
    hands_observed: int = 0
    hands_vpip: int = 0
    hands_pfr: int = 0
    total_bets_raises: int = 0
    total_calls: int = 0
    recent_drawdown_bb: float = 0.0
    recent_bad_beats: int = 0
    tilt_probability: float = 0.0
    last_seen: float = 0.0

    @property
    def vpip_pct(self) -> float:
        return (self.hands_vpip / self.hands_observed * 100.0) if self.hands_observed > 0 else 0.0

    @property
    def pfr_pct(self) -> float:
        return (self.hands_pfr / self.hands_observed * 100.0) if self.hands_observed > 0 else 0.0

    @property
    def aggression_factor(self) -> float:
        return (self.total_bets_raises / max(1, self.total_calls))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "hands_observed": self.hands_observed,
            "hands_vpip": self.hands_vpip,
            "hands_pfr": self.hands_pfr,
            "total_bets_raises": self.total_bets_raises,
            "total_calls": self.total_calls,
            "recent_drawdown_bb": round(self.recent_drawdown_bb, 2),
            "recent_bad_beats": self.recent_bad_beats,
            "tilt_probability": round(self.tilt_probability, 3),
            "last_seen": self.last_seen,
            "vpip_pct": round(self.vpip_pct, 1),
            "pfr_pct": round(self.pfr_pct, 1),
            "aggression_factor": round(self.aggression_factor, 2),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OpponentProfile":
        return cls(
            name=d.get("name", "Unknown"),
            hands_observed=d.get("hands_observed", 0),
            hands_vpip=d.get("hands_vpip", 0),
            hands_pfr=d.get("hands_pfr", 0),
            total_bets_raises=d.get("total_bets_raises", 0),
            total_calls=d.get("total_calls", 0),
            recent_drawdown_bb=d.get("recent_drawdown_bb", 0.0),
            recent_bad_beats=d.get("recent_bad_beats", 0),
            tilt_probability=d.get("tilt_probability", 0.0),
            last_seen=d.get("last_seen", 0.0),
        )


class OpponentProfileStore:
    """Persistent storage for opponent HUD profiles across sessions and tables."""

    def __init__(self, filepath: str = "data/opponent_profiles.json"):
        self.filepath = filepath
        self.profiles: Dict[str, OpponentProfile] = {}
        self.load()

    def get_or_create(self, name: str) -> OpponentProfile:
        if name not in self.profiles:
            self.profiles[name] = OpponentProfile(name=name, last_seen=time.time())
        return self.profiles[name]

    def update_from_telemetry(self, name: str, telem: "OpponentTelemetry") -> None:
        prof = self.get_or_create(name)
        prof.hands_observed = telem.hands_observed
        prof.hands_vpip = telem.hands_vpip
        prof.hands_pfr = telem.hands_pfr
        prof.total_bets_raises = telem.total_bets_raises
        prof.total_calls = telem.total_calls
        prof.recent_drawdown_bb = telem.recent_drawdown_bb
        prof.recent_bad_beats = telem.recent_bad_beats
        prof.tilt_probability = telem.tilt_probability
        prof.last_seen = time.time()
        self.save()

    def sync_to_telemetry(self, name: str, telem: "OpponentTelemetry") -> None:
        if name in self.profiles:
            prof = self.profiles[name]
            telem.hands_observed = prof.hands_observed
            telem.hands_vpip = prof.hands_vpip
            telem.hands_pfr = prof.hands_pfr
            telem.total_bets_raises = prof.total_bets_raises
            telem.total_calls = prof.total_calls
            telem.recent_drawdown_bb = prof.recent_drawdown_bb
            telem.recent_bad_beats = prof.recent_bad_beats
            telem.tilt_probability = prof.tilt_probability

    def save(self, filepath: Optional[str] = None) -> None:
        target = filepath or self.filepath
        try:
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                json.dump({name: p.to_dict() for name, p in self.profiles.items()}, f, indent=2)
        except Exception:
            pass

    def load(self, filepath: Optional[str] = None) -> None:
        target = filepath or self.filepath
        if os.path.exists(target):
            try:
                with open(target, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for name, p_data in data.items():
                        self.profiles[name] = OpponentProfile.from_dict(p_data)
            except Exception:
                pass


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
        self.last_regulation_report = None

        # Opponent modeling modules
        self.opp_telemetry = OpponentTelemetry()
        self.cti_detector = CompositeTiltDetector()
        self.opp_store = OpponentProfileStore()
        self.current_opp_name: str = "default_opponent"
        self.opponent_tilted: bool = False
        self.current_position: str = "BTN"
        self.current_num_opponents: int = 1

    def load_opponent_profile(self, name: str) -> None:
        """Load persistent profile for named opponent to initialize telemetry immediately."""
        self.current_opp_name = name
        self.opp_store.sync_to_telemetry(name, self.opp_telemetry)
        if self.opp_telemetry.tilt_probability >= 0.45 or (
            self.opp_telemetry.hands_observed >= 8
            and (self.opp_telemetry.total_bets_raises / max(1, self.opp_telemetry.total_calls)) >= 2.0
        ):
            self.opponent_tilted = True

    def observe_hand_result(self, summary: HandSummary) -> None:
        opp_id = 1 - self.player_id

        # 1. Self-regulation update
        triggers = self.trigger_detector.evaluate_hand_for_player(self.player_id, summary)
        self.trigger_detector.apply_triggers_to_state(self.state, triggers)
        if self.regulator.should_regulate(self.state):
            self.last_regulation_report = self.regulator.regulate(self.state)
            self.range_consolidated = True
        else:
            self.range_consolidated = False
            self.last_regulation_report = None

        # 2. Opponent tilt update via Composite Tilt Indicator
        tilt_prob = self.cti_detector.update(opp_id, summary, self.opp_telemetry)
        self.opponent_tilted = (tilt_prob >= 0.45)

        # 3. Persistent HUD store update
        opp_name = getattr(summary, "opp_name", self.current_opp_name)
        self.opp_store.update_from_telemetry(opp_name, self.opp_telemetry)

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
            equity = raw_equity
        else:
            raw_equity, _, _ = calculate_equity_monte_carlo(
                hole_cards=curr_player.hole_cards,
                board=game.board,
                num_simulations=self.mc_sims,
                rng=self.rng,
            )
            equity = raw_equity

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
            from emo_poker.engine.ranges import cards_to_notation, CO_RANGE
            notation = cards_to_notation(curr_player.hole_cards[0], curr_player.hole_cards[1])
            in_range = is_hand_in_position_range(curr_player.hole_cards, pos)
            fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
            call_action = next((a for a in legal_actions if a.action_type == ActionType.CALL), None)

            # Free check in unraised pot (e.g. Big Blind)
            if has_check and call_cost == 0:
                if in_range and bet_action and pos in ("BTN", "CO", "SB"):
                    return bet_action
                return Action(ActionType.CHECK)

            # Unopened pot: open-raise with in-range hands
            if has_check and bet_action:
                if in_range:
                    return bet_action
                return Action(ActionType.CHECK)

            # Facing a bet or raise preflop
            if has_call:
                # 3-bet premium monsters
                if notation in {"AA", "KK", "QQ", "JJ", "AKs", "AKo"}:
                    if raise_action:
                        return raise_action
                    return call_action or legal_actions[0]

                # Defend in-range / solid hands facing standard raises (up to 5 BBs)
                if (in_range or notation in CO_RANGE) and call_cost <= 5 * game.big_blind:
                    return call_action or legal_actions[0]

                # Fold trash or out-of-range hands facing a bet
                if fold_action:
                    return fold_action
                return legal_actions[0]

        # 3. Tripled-Board / Under-Boat Defense on River
        is_river = len(game.board) == 5
        if is_river and len(curr_player.hole_cards) == 2:
            b_ranks = [c.rank.value for c in game.board]
            rank_counts = {r: b_ranks.count(r) for r in set(b_ranks)}
            has_trips_on_board = any(cnt >= 3 for cnt in rank_counts.values())

            if has_trips_on_board:
                trip_rank = next(r for r, cnt in rank_counts.items() if cnt >= 3)
                h_ranks = [c.rank.value for c in curr_player.hole_cards]
                has_quads = (trip_rank in h_ranks)
                has_overpair = (h_ranks[0] == h_ranks[1] and h_ranks[0] in (14, 13))

                # Hero holds an under-boat (e.g. 9-9-9-Q-Q or 9-9-9-J-J)
                if not has_quads and not has_overpair:
                    # Disallow 3-betting or shoving on river into opponent aggression
                    raise_action = None
                    all_in_action = None
                    # If facing a heavy raise or all-in (> 20 BB or > 40% pot), fold
                    if has_call and call_cost >= max(int(pot * 0.40), 20 * game.big_blind):
                        fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
                        if fold_action:
                            return fold_action

        # 4. Danger Board Protection (4-to-a-straight or 4-to-a-flush)
        if len(game.board) >= 4 and is_danger_board(game.board):
            from emo_poker.engine.evaluator import evaluate_hand_score, HandType
            all_c = list(curr_player.hole_cards) + list(game.board)
            hero_score = evaluate_hand_score(all_c)

            b_suits = [c.suit for c in game.board]
            flush_suit = next((s for s in set(b_suits) if b_suits.count(s) >= 4), None)
            has_nut_flush = False
            if flush_suit is not None:
                has_nut_flush = any(c.suit == flush_suit and int(c.rank) in (14, 13) for c in curr_player.hole_cards)

            # If hero does not hold a Nut Flush, Full House, or Quads:
            if hero_score[0] <= HandType.THREE_OF_A_KIND or (flush_suit is not None and not has_nut_flush and hero_score[0] < HandType.FULL_HOUSE):
                bet_action = None
                raise_action = None
                all_in_action = None
                # If facing a bet > 20% pot, strictly fold!
                if has_call and call_cost >= max(int(pot * 0.20), game.big_blind):
                    fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
                    if fold_action:
                        return fold_action

        # 5. Multiway Turn/River Discipline (Plugging Hand #314 Draw-Chasing Leak)
        is_turn_or_river = len(game.board) in (4, 5)
        if n_opp >= 2 and is_turn_or_river and has_call:
            if call_cost >= max(int(pot * 0.25), game.big_blind * 2):
                from emo_poker.engine.evaluator import evaluate_hand_score, HandType
                all_c = list(curr_player.hole_cards) + list(game.board)
                hero_score = evaluate_hand_score(all_c)
                b_max = max(int(c.rank) for c in game.board)
                has_top_pair_or_better = (hero_score[0] >= HandType.TWO_PAIR) or (
                    hero_score[0] == HandType.ONE_PAIR and any(int(c.rank) >= b_max for c in curr_player.hole_cards)
                )
                if not has_top_pair_or_better:
                    pot_odds = call_cost / (pot + call_cost) if (pot + call_cost) > 0 else 0.5
                    outs, _, _ = detect_draw_outs(curr_player.hole_cards, game.board)
                    if outs < 12 or raw_equity < pot_odds * 1.35:
                        fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
                        if fold_action:
                            return fold_action

        # 6. Flop Check-Raise Semi-Bluffing on Strong / Combo Draws (Uncapping Checking Ranges)
        if len(game.board) == 3 and has_call and raise_action:
            outs, is_flush_draw, is_oesd = detect_draw_outs(curr_player.hole_cards, game.board)
            if outs >= 12:
                # Monster combo draw (12+ outs): 100% check-raise
                return raise_action
            elif outs >= 8:
                # Strong draw (8-9 outs): 18% check-raise semi-bluff (5% if range consolidated)
                semi_bluff_freq = 0.05 if self.range_consolidated else 0.18
                if roll < semi_bluff_freq:
                    return raise_action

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

            # Punish small c-bets with Top Pair or Overpair
            if len(game.board) in (3, 4) and call_cost <= 2 * game.big_blind and raise_action:
                b_max = max(int(c.rank) for c in game.board) if game.board else 0
                has_top_pair_or_over = any(int(c.rank) >= b_max for c in curr_player.hole_cards)
                if has_top_pair_or_over and equity >= 0.55:
                    return raise_action

            value_raise_threshold = 0.75 if n_opp == 1 else 0.45
            from emo_poker.engine.evaluator import evaluate_hand_score, HandType
            all_c = list(curr_player.hole_cards) + list(game.board)
            hero_score = evaluate_hand_score(all_c)

            if equity >= value_raise_threshold and raise_action:
                # Value raise only with made hands (pair or better), not pure air/draws
                if hero_score[0] >= HandType.ONE_PAIR:
                    return raise_action

            # ========================================================
            # LEAK PLUG 1: One-Pair Stack-Off Cap on Turn/River (Hand #10464)
            # Avoid calling off > 30 BB or > 35% stack with only One Pair
            # ========================================================
            if len(game.board) in (4, 5) and hero_score[0] <= HandType.ONE_PAIR:
                if call_cost >= max(int(curr_player.stack * 0.35), 30 * game.big_blind):
                    if not self.opponent_tilted:
                        fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
                        if fold_action:
                            return fold_action

            # ========================================================
            # LEAK PLUG 2: Counterfeited Two-Pair River Defense (Hand #10555)
            # Board paired a high card on river; fold when two pair is counterfeited
            # ========================================================
            if len(game.board) == 5 and hero_score[0] == HandType.TWO_PAIR:
                b_ranks = [c.rank.value for c in game.board]
                rank_counts = {r: b_ranks.count(r) for r in set(b_ranks)}
                board_has_pair = any(cnt >= 2 for cnt in rank_counts.values())
                h_ranks = [c.rank.value for c in curr_player.hole_cards]
                is_pocket_pair = (h_ranks[0] == h_ranks[1])
                if board_has_pair and not is_pocket_pair:
                    board_pair_rank = next(r for r, cnt in rank_counts.items() if cnt >= 2)
                    if board_pair_rank not in h_ranks:
                        if call_cost >= max(int(pot * 0.25), 10 * game.big_blind):
                            if not self.opponent_tilted:
                                fold_action = next((a for a in legal_actions if a.action_type == ActionType.FOLD), None)
                                if fold_action:
                                    return fold_action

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
        if getattr(self, "current_opp_name", None) and hasattr(self, "opp_store"):
            self.opp_store.sync_to_telemetry(self.current_opp_name, self.opp_telemetry)
