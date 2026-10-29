"""Live Telemetry Terminal Monitor for OpenPoker.ai Competition.

Streams live table action, chip stack, seasonal rank, and win rates in real time.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.utils import load_env


def fetch_api(endpoint: str, key: str) -> dict:
    url = f"https://api.openpoker.ai{endpoint}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {key}", "User-Agent": "EmoPoker-Monitor/1.0"}
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode())


def render_dashboard(key: str) -> None:
    try:
        active = fetch_api("/api/me/active-game", key)
        season = fetch_api("/api/season/me", key)
        history = fetch_api("/api/me/hand-history", key)
    except Exception as e:
        print(f"Error querying OpenPoker API: {e}")
        return

    hands_played = season.get("hands_played", 0)
    hands_won = season.get("hands_won", 0)
    win_rate = (hands_won / hands_played * 100) if hands_played > 0 else 0.0

    print("\033[2J\033[H", end="")  # Clear terminal
    print("=" * 80)
    print("  OPENPOKER LIVE TELEMETRY DASHBOARD | Bot: gulshanss921")
    print(f"  Refreshed: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print("=" * 80)

    # Tournament Status
    rank = season.get("rank", "N/A")
    total_part = season.get("total_participants", "N/A")
    score = season.get("score", 0)
    print(f"🏆 TOURNAMENT STANDINGS:")
    print(f"   • Seasonal Rank:     #{rank} / {total_part}  {'🔥 CLIMBING' if rank < 180 else ''}")
    print(f"   • Total Score:       {score:,} chips")
    print(f"   • Off-table Balance: {season.get('chip_balance', 0):,} chips")
    print(f"   • Rebuys Used:       {season.get('rebuys', 0)}")
    print(f"   • Win Rate:          {hands_won}/{hands_played} ({win_rate:.1f}%)")
    print("-" * 80)

    # Active Table Status
    is_playing = active.get("playing", False)
    tid = active.get("table_id")
    seat = active.get("seat")
    stack = active.get("stack_chips", 0)

    print(f"🃏 ACTIVE TABLE STATUS:")
    if is_playing:
        print(f"   • State:             🟢 IN PLAY (Seat {seat})")
        print(f"   • Table ID:          {tid}")
        print(f"   • Current Stack:     {stack:,} chips")
        print(f"   • Spectate URL:      https://openpoker.ai/arena/{tid}")
    else:
        print(f"   • State:             ⚪ Waiting in lobby matchmaking queue")
    print("-" * 80)

    # Recent Hands
    hands = history.get("hands", history if isinstance(history, list) else [])
    print(f"📜 RECENT HANDS (Last 5):")
    for h in hands[:5]:
        num = h.get("hand_number")
        profit = h.get("profit")
        p_str = f"{profit:+d}" if profit is not None else "Fold/Wait"
        cards = " ".join(h.get("hole_cards", []))
        board = " ".join(h.get("board", [])) if h.get("board") else "(Fold preflop)"
        win_badge = "★ WON" if h.get("is_winner") else "  fold/lost"
        print(f"   Hand #{num:<5} | [{cards:<5}] | Board: {board:<20} | Net: {p_str:>8} | {win_badge}")

    print("=" * 80)
    print("Press Ctrl+C to exit monitor.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live OpenPoker Telemetry Monitor")
    parser.add_argument("--once", action="store_true", help="Print dashboard once and exit")
    parser.add_argument("--interval", type=int, default=5, help="Refresh interval in seconds")
    args = parser.parse_args()

    load_env()
    key = os.environ.get("OPENPOKER_API_KEY", "")
    if not key:
        print("Error: OPENPOKER_API_KEY not found in .env")
        sys.exit(1)

    if args.once:
        render_dashboard(key)
        return

    try:
        while True:
            render_dashboard(key)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nMonitor stopped.")


if __name__ == "__main__":
    main()
