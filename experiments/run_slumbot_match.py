"""CLI Runner for Live Match against Slumbot API (slumbot.com)."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.agents.opponent_modeler import FullEmoPokerAgent
from emo_poker.tournaments.slumbot_client import SlumbotAPIClient, SlumbotMatchRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Live Heads-Up Match against Slumbot API")
    parser.add_argument("--hands", type=int, default=10, help="Number of hands to play against Slumbot")
    parser.add_argument("--delay", type=float, default=0.4, help="Delay in seconds between hands")
    args = parser.parse_args()

    print("=" * 80)
    print("  LIVE SLUMBOT API MATCH (Eric Jackson's Benchmark GTO Bot)")
    print("=" * 80)
    print(f"• Target Endpoint: https://slumbot.com/api")
    print(f"• Hands to play: {args.hands}")

    agent = FullEmoPokerAgent(name="EmoPoker_Predator")
    client = SlumbotAPIClient()
    runner = SlumbotMatchRunner(agent=agent, client=client)

    print(f"\n[Starting match as {agent.name}] ...\n")
    results = runner.run_match(num_hands=args.hands, delay_sec=args.delay)

    print("\n" + "=" * 90)
    print(f"{'Hand #':<8} | {'Hole Cards':<12} | {'Board':<22} | {'Action Sequence':<24} | {'Net Chips'}")
    print("-" * 90)
    total_winnings = 0
    for res in results:
        h_cards = " ".join(res.hole_cards)
        b_cards = " ".join(res.board) if res.board else "(Preflop fold)"
        print(
            f"{res.hand_num:<8} | "
            f"{h_cards:<12} | "
            f"{b_cards:<22} | "
            f"{res.action_sequence:<24} | "
            f"{res.client_winnings:>9}"
        )
        total_winnings = res.session_total
    print("=" * 90)
    print(f"\n✓ Match Completed! Final Session Total against Slumbot: {total_winnings:+d} chips.")


if __name__ == "__main__":
    main()
