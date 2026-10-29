"""Tilt triggers and psychological event detection for poker hand telemetry."""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from emo_poker.affective.state import AffectiveState
from emo_poker.engine.evaluator import HandType, evaluate_hand
from emo_poker.engine.game import HandSummary, Street
from emo_poker.extractor.ontology import TiltType


class TriggerType(str, Enum):
    BAD_BEAT = "bad_beat"              # High equity hand cracked on turn or river
    COOLER = "cooler"                  # Monster hand losing to higher monster
    DRAWDOWNSWING = "drawdown"          # Consecutive losing streak / chip deficit
    CAUGHT_BLUFF = "caught_bluff"      # Aggressive bluff picked off
    OPPONENT_PRESSURE = "opponent_pressure" # Relentless raises by opponent


@dataclass
class TriggerEvent:
    trigger_type: TriggerType
    tilt_profile: TiltType
    severity: float  # [0.0, 1.0]
    description: str


class TriggerDetector:
    """Analyzes hand summaries to detect psychological tilt triggers."""

    def __init__(self, big_blind: int = 10):
        self.big_blind = big_blind
        self.consecutive_losses: int = 0
        self.session_deficit_bb: float = 0.0

    def evaluate_hand_for_player(
        self,
        player_id: int,
        summary: HandSummary,
    ) -> List[TriggerEvent]:
        """Detect any tilt triggers experienced by player_id during the completed hand."""
        triggers: List[TriggerEvent] = []
        is_winner = player_id in summary.winners
        delta = summary.chip_deltas.get(player_id, 0)
        delta_bb = delta / self.big_blind

        if is_winner:
            self.consecutive_losses = max(0, self.consecutive_losses - 1)
            self.session_deficit_bb = max(0.0, self.session_deficit_bb - delta_bb)
            return triggers

        # Player lost or split in disadvantage
        self.consecutive_losses += 1
        self.session_deficit_bb += abs(delta_bb)

        # 1. Bad Beat Detection: Check pre-turn or pre-river equity snapshots
        if summary.equity_snapshots:
            for snap in summary.equity_snapshots:
                eq = snap.p0_equity if player_id == 0 else snap.p1_equity
                if snap.street in (Street.FLOP, Street.TURN) and eq >= 0.72:
                    # Lost despite having >= 72% equity on flop/turn
                    severity = min(1.0, (eq - 0.5) * 2.0 * (summary.pot_size / (50 * self.big_blind)))
                    triggers.append(
                        TriggerEvent(
                            trigger_type=TriggerType.BAD_BEAT,
                            tilt_profile=TiltType.INJUSTICE,
                            severity=max(0.4, severity),
                            description=(
                                f"Bad beat on {snap.street.name}: Held {eq*100:.1f}% equity "
                                f"in a {summary.pot_size} chip pot and lost."
                            ),
                        )
                    )
                    break

        # 2. Cooler Detection: Lost with Full House, Flush, or Straight
        if summary.showdown_occurred and len(summary.board) >= 5:
            my_cards = summary.player_cards.get(player_id, [])
            if my_cards:
                score, name = evaluate_hand(my_cards + summary.board)
                # Flush, Full house, or Quads
                if score[0] in (HandType.FULL_HOUSE, HandType.FLUSH, HandType.STRAIGHT):
                    triggers.append(
                        TriggerEvent(
                            trigger_type=TriggerType.COOLER,
                            tilt_profile=TiltType.INJUSTICE,
                            severity=0.65,
                            description=f"Cooler: Lost showdown holding strong hand '{name}'.",
                        )
                    )

        # 3. Caught Bluff Detection (Mistake Tilt)
        # If player lost a large pot after going all in or betting heavily
        pot_lost_bb = abs(delta_bb)
        if pot_lost_bb >= 20.0 and summary.showdown_occurred:
            my_cards = summary.player_cards.get(player_id, [])
            if my_cards:
                score, _ = evaluate_hand(my_cards + summary.board)
                if score[0] <= HandType.ONE_PAIR:
                    triggers.append(
                        TriggerEvent(
                            trigger_type=TriggerType.CAUGHT_BLUFF,
                            tilt_profile=TiltType.MISTAKE,
                            severity=0.55,
                            description=(
                                f"Caught Bluff: Lost {pot_lost_bb:.1f} BBs holding only "
                                f"marginal hand at showdown."
                            ),
                        )
                    )

        # 4. Drawdown / Cumulative Run-Bad Tilt
        if self.consecutive_losses >= 4 or self.session_deficit_bb >= 50.0:
            sev = min(1.0, 0.3 + (self.consecutive_losses * 0.08) + (self.session_deficit_bb / 200.0))
            profile = TiltType.DESPERATION if self.session_deficit_bb >= 60.0 else TiltType.RUN_BAD
            triggers.append(
                TriggerEvent(
                    trigger_type=TriggerType.DRAWDOWNSWING,
                    tilt_profile=profile,
                    severity=sev,
                    description=(
                        f"Cumulative Run Bad: {self.consecutive_losses} consecutive losses, "
                        f"session down {self.session_deficit_bb:.1f} BBs."
                    ),
                )
            )

        return triggers

    def apply_triggers_to_state(
        self, state: AffectiveState, triggers: List[TriggerEvent]
    ) -> None:
        """Update the affective state vector in response to detected triggers."""
        if not triggers:
            state.natural_decay()
            return

        for trig in triggers:
            # Increase tilt proportionally to trigger severity and inverse of composure
            tilt_increase = trig.severity * (1.2 - 0.5 * state.composure)
            state.tilt = min(1.0, state.tilt + tilt_increase)
            # Degrade composure
            state.composure = max(0.1, state.composure - trig.severity * 0.3)
            # Update tilt profile
            state.active_tilt_type = trig.tilt_profile

            # Adjust risk sensitivity:
            # In desperation/injustice tilt, players become reckless (risk_sensitivity increases)
            if trig.tilt_profile in (TiltType.DESPERATION, TiltType.INJUSTICE, TiltType.REVENGE):
                state.risk_sensitivity = min(1.0, state.risk_sensitivity + trig.severity * 0.25)
            elif trig.tilt_profile == TiltType.MISTAKE:
                # Mistake tilt often leads to either gun-shy passive play or violent overcorrection
                state.risk_sensitivity = max(0.2, state.risk_sensitivity - trig.severity * 0.15)

        state.clamp()
