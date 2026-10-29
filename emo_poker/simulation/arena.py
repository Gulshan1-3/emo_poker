"""Simulation Arena for heads-up poker matches and tournament benchmarking."""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame
from emo_poker.simulation.metrics import PerformanceMetrics, compute_metrics


@dataclass
class MatchResult:
    agent_names: Tuple[str, str]
    total_hands_played: int
    metrics: Dict[int, PerformanceMetrics]
    chip_deltas: Dict[int, List[int]]
    tilt_history: Dict[int, List[float]]
    regulation_events_fired: int
    opponent_tilt_detected_count: int


class PokerArena:
    """Manages multi-hand matches between two poker agents with automated rebuys and telemetry."""

    def __init__(
        self,
        agent0: BasePokerAgent,
        agent1: BasePokerAgent,
        starting_stack: int = 1000,
        small_blind: int = 5,
        big_blind: int = 10,
        rng: Optional[random.Random] = None,
        snapshot_sims: int = 50,
    ):
        self.agent0 = agent0
        self.agent1 = agent1
        self.agent0.player_id = 0
        self.agent1.player_id = 1
        self.starting_stack = starting_stack
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.rng = rng or random.Random()
        self.snapshot_sims = snapshot_sims

        self.game = PokerGame(
            player_names=(agent0.name, agent1.name),
            starting_stacks=(starting_stack, starting_stack),
            small_blind=small_blind,
            big_blind=big_blind,
            rng=self.rng,
            snapshot_sims=snapshot_sims,
        )

    def run_match(self, num_hands: int = 1000, rebuy_threshold_bb: int = 20) -> MatchResult:
        """Execute a match over num_hands, recording financial and affective metrics."""
        self.agent0.reset()
        self.agent1.reset()

        chip_deltas: Dict[int, List[int]] = {0: [], 1: []}
        tilt_history: Dict[int, List[float]] = {0: [], 1: []}
        showdowns_won: Dict[int, int] = {0: 0, 1: 0}
        total_showdowns = 0
        regulation_events = 0
        opp_tilt_detections = 0

        rebuy_amount = self.starting_stack

        for hand_idx in range(num_hands):
            # Check for stack rebuys (cash game style)
            for p in self.game.players:
                if p.stack < (rebuy_threshold_bb * self.big_blind):
                    p.stack = rebuy_amount

            self.game.start_new_hand()

            # Play the hand to completion
            summary: Optional[HandSummary] = None
            while not self.game.is_hand_over():
                curr_idx = self.game.current_player_idx
                agent = self.agent0 if curr_idx == 0 else self.agent1
                legal_actions = self.game.get_legal_actions()
                if not legal_actions:
                    break

                action = agent.select_action(self.game, legal_actions)
                summary = self.game.step(action)

            assert summary is not None

            # Notify both agents of hand completion
            self.agent0.observe_hand_result(summary)
            self.agent1.observe_hand_result(summary)

            # Record chip deltas
            chip_deltas[0].append(summary.chip_deltas.get(0, 0))
            chip_deltas[1].append(summary.chip_deltas.get(1, 0))

            if summary.showdown_occurred:
                total_showdowns += 1
                if 0 in summary.winners:
                    showdowns_won[0] += 1
                if 1 in summary.winners:
                    showdowns_won[1] += 1

            # Telemetry for affective state
            t0 = getattr(getattr(self.agent0, "state", None), "tilt", 0.0)
            t1 = getattr(getattr(self.agent1, "state", None), "tilt", 0.0)
            tilt_history[0].append(t0)
            tilt_history[1].append(t1)

            # Track regulation count
            reg_cnt = getattr(self.agent0, "regulation_event_count", 0)
            regulation_events = reg_cnt

            # Track opponent tilt detection count
            if getattr(self.agent0, "opponent_tilted", False):
                opp_tilt_detections += 1

        metrics0 = compute_metrics(
            chip_deltas[0],
            big_blind=self.big_blind,
            showdowns_won=showdowns_won[0],
            total_showdowns=total_showdowns,
        )
        metrics1 = compute_metrics(
            chip_deltas[1],
            big_blind=self.big_blind,
            showdowns_won=showdowns_won[1],
            total_showdowns=total_showdowns,
        )

        return MatchResult(
            agent_names=(self.agent0.name, self.agent1.name),
            total_hands_played=num_hands,
            metrics={0: metrics0, 1: metrics1},
            chip_deltas=chip_deltas,
            tilt_history=tilt_history,
            regulation_events_fired=regulation_events,
            opponent_tilt_detected_count=opp_tilt_detections,
        )
