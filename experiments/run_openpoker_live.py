"""CLI Runner for Live OpenPoker.ai Table Deployment."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.agents.opponent_modeler import FullEmoPokerAgent
from emo_poker.tournaments.openpoker_client import OpenPokerWSClient
from emo_poker.utils import load_env


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy EmoPoker to Live OpenPoker.ai Tables")
    parser.add_argument("--hands", type=int, default=50, help="Maximum hands to play in session")
    parser.add_argument("--buy-in", type=int, default=2000, help="Lobby buy-in chips (1000-5000)")
    parser.add_argument("--url", type=str, default="wss://openpoker.ai/ws", help="OpenPoker WebSocket URL")
    args = parser.parse_args()

    load_env()
    key = os.environ.get("OPENPOKER_API_KEY", "")

    if not key:
        print("✗ Error: OPENPOKER_API_KEY not found in environment or .env file.")
        print("Please ensure .env contains: OPENPOKER_API_KEY=<your-api-key>")
        sys.exit(1)

    agent = FullEmoPokerAgent(name="EmoPoker_Predator", mc_sims=35)
    client = OpenPokerWSClient(agent=agent, api_key=key, ws_url=args.url)

    try:
        asyncio.run(client.connect_and_play(max_hands=args.hands, buy_in=args.buy_in))
    except KeyboardInterrupt:
        print("\n• Match session stopped by user.")


if __name__ == "__main__":
    main()
