"""CLI Runner for OpenPoker.ai Style Round-Robin Tournament League."""

import argparse
import random
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.agents.emo_regulated_agent import EmoRegulatedAgent
from emo_poker.agents.opponent_modeler import FullEmoPokerAgent
from emo_poker.agents.tilted_agent import TiltedAgent
from emo_poker.tournaments.competitors import (
    AdaptiveExploiterBot,
    AggroIsolatorBot,
    DeepCFRGTOBot,
)
from emo_poker.tournaments.league import TournamentLeague


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenPoker AI Competitors Tournament")
    parser.add_argument("--hands-per-match", type=int, default=50, help="Hands played per head-to-head match")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # 6 Competitor Pool
    competitors = [
        FullEmoPokerAgent(name="1. Full_Emo_Predator", rng=random.Random(args.seed + 1)),
        EmoRegulatedAgent(name="2. Emo_Regulated_Pro", rng=random.Random(args.seed + 2)),
        DeepCFRGTOBot(name="3. DeepCFR_GTO_Bot", rng=random.Random(args.seed + 3)),
        AggroIsolatorBot(name="4. Aggro_Isolator_Bot", rng=random.Random(args.seed + 4)),
        AdaptiveExploiterBot(name="5. Adaptive_Exploiter_Bot", rng=random.Random(args.seed + 5)),
        TiltedAgent(name="6. Tilted_Unregulated", rng=random.Random(args.seed + 6)),
    ]

    league = TournamentLeague(
        agents=competitors,
        hands_per_match=args.hands_per_match,
        starting_stack=1000,
        big_blind=10,
        rng=rng,
    )

    league.run_tournament(verbose=True)


if __name__ == "__main__":
    main()
