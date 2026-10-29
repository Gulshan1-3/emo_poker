"""Round-Robin Tournament League Runner for Poker AI Competitions."""

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from emo_poker.agents.base import BasePokerAgent
from emo_poker.simulation.arena import PokerArena


@dataclass
class StandingEntry:
    agent_name: str
    matches_played: int
    matches_won: int
    matches_lost: int
    matches_tied: int
    points: int
    total_net_chips: int
    win_rate_mbb_per_hand: float


class TournamentLeague:
    """Manages round-robin tournaments across a pool of competing poker bots."""

    def __init__(
        self,
        agents: List[BasePokerAgent],
        hands_per_match: int = 100,
        starting_stack: int = 1000,
        big_blind: int = 10,
        rng: Optional[random.Random] = None,
    ):
        self.agents = agents
        self.hands_per_match = hands_per_match
        self.starting_stack = starting_stack
        self.big_blind = big_blind
        self.rng = rng or random.Random()

        # Scorecard
        self.stats: Dict[str, Dict] = {
            a.name: {
                "won": 0, "lost": 0, "tied": 0, "points": 0,
                "net_chips": 0, "total_hands": 0
            }
            for a in self.agents
        }

    def run_tournament(self, verbose: bool = True) -> List[StandingEntry]:
        """Execute round-robin schedule: each bot plays every other bot."""
        n = len(self.agents)
        if verbose:
            print("=" * 80)
            print(f"  OPENPOKER ROUND-ROBIN TOURNAMENT LEAGUE ({n} Bots, {self.hands_per_match} hands/match)")
            print("=" * 80)

        match_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                match_count += 1
                bot_a = self.agents[i]
                bot_b = self.agents[j]

                if verbose:
                    print(f"\n[Match {match_count}] {bot_a.name} vs {bot_b.name} ({self.hands_per_match} hands)...")

                arena = PokerArena(
                    agent0=bot_a,
                    agent1=bot_b,
                    starting_stack=self.starting_stack,
                    big_blind=self.big_blind,
                    rng=self.rng,
                )
                res = arena.run_match(num_hands=self.hands_per_match)

                chips_a = res.metrics[0].net_chips
                chips_b = res.metrics[1].net_chips

                self.stats[bot_a.name]["net_chips"] += chips_a
                self.stats[bot_b.name]["net_chips"] += chips_b
                self.stats[bot_a.name]["total_hands"] += self.hands_per_match
                self.stats[bot_b.name]["total_hands"] += self.hands_per_match

                if chips_a > chips_b:
                    self.stats[bot_a.name]["won"] += 1
                    self.stats[bot_a.name]["points"] += 3
                    self.stats[bot_b.name]["lost"] += 1
                    winner_str = f"Winner: {bot_a.name} (+{chips_a} chips)"
                elif chips_b > chips_a:
                    self.stats[bot_b.name]["won"] += 1
                    self.stats[bot_b.name]["points"] += 3
                    self.stats[bot_a.name]["lost"] += 1
                    winner_str = f"Winner: {bot_b.name} (+{chips_b} chips)"
                else:
                    self.stats[bot_a.name]["tied"] += 1
                    self.stats[bot_a.name]["points"] += 1
                    self.stats[bot_b.name]["tied"] += 1
                    self.stats[bot_b.name]["points"] += 1
                    winner_str = "Tie (0 chip delta)"

                if verbose:
                    print(f"  ↳ Result: {winner_str}")

        standings = self.get_standings()

        if verbose:
            self.print_leaderboard(standings)

        return standings

    def get_standings(self) -> List[StandingEntry]:
        """Compute sorted tournament standings by points, then total net chips."""
        entries = []
        for name, data in self.stats.items():
            played = data["won"] + data["lost"] + data["tied"]
            total_hands = max(1, data["total_hands"])
            mbb_per_hand = (data["net_chips"] / (self.big_blind * total_hands)) * 1000.0

            entries.append(
                StandingEntry(
                    agent_name=name,
                    matches_played=played,
                    matches_won=data["won"],
                    matches_lost=data["lost"],
                    matches_tied=data["tied"],
                    points=data["points"],
                    total_net_chips=data["net_chips"],
                    win_rate_mbb_per_hand=round(mbb_per_hand, 1),
                )
            )

        # Sort by points (descending), then total net chips (descending)
        entries.sort(key=lambda x: (x.points, x.total_net_chips), reverse=True)
        return entries

    def print_leaderboard(self, standings: List[StandingEntry]) -> None:
        """Print formatted leaderboard table."""
        print("\n" + "=" * 90)
        print(f"{'Rank':<4} | {'Bot Name':<28} | {'Pts':<4} | {'W-L-T':<8} | {'Net Chips':<12} | {'Win Rate (mbb/h)'}")
        print("-" * 90)
        for rank, entry in enumerate(standings, start=1):
            wlt = f"{entry.matches_won}-{entry.matches_lost}-{entry.matches_tied}"
            print(
                f"{rank:<4} | "
                f"{entry.agent_name:<28} | "
                f"{entry.points:<4} | "
                f"{wlt:<8} | "
                f"{entry.total_net_chips:>12} | "
                f"{entry.win_rate_mbb_per_hand:>16.1f}"
            )
        print("=" * 90)
