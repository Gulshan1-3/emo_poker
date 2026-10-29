"""4-Way Ablation Benchmark Experiment for EmoPoker.

Compares:
1. GTO Baseline (Emotionless EV maximizer)
2. Unregulated Tilted Agent (Emotional without regulation)
3. Emo-Regulated Pro (System 1 GTO + System 2 Self-Regulation)
4. Full Emo Predator (Self-Regulation + Opponent Tilt Exploitation)

Against a challenging high-variance opponent (Tilted Maniac).
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.agents.archetypes import CallingStationAgent, ManiacAgent
from emo_poker.agents.emo_regulated_agent import EmoRegulatedAgent
from emo_poker.agents.gto_heuristic import GTOHeuristicAgent
from emo_poker.agents.opponent_modeler import FullEmoPokerAgent
from emo_poker.agents.tilted_agent import TiltedAgent
from emo_poker.simulation.arena import MatchResult, PokerArena


def run_ablation(num_hands: int = 300, seed: int = 42) -> Dict[str, Any]:
    print("=" * 80)
    print(f"  EMO-POKER 4-WAY ABLATION EXPERIMENT ({num_hands} hands per match, Seed={seed})")
    print("=" * 80)

    results_summary: Dict[str, Any] = {}

    configs = [
        ("1. GTO Baseline", lambda r: GTOHeuristicAgent(name="GTO_Baseline", rng=r)),
        ("2. Unregulated Tilted", lambda r: TiltedAgent(name="Unregulated_Tilted", rng=r)),
        ("3. Emo-Regulated Pro", lambda r: EmoRegulatedAgent(name="Emo_Regulated_Pro", rng=r)),
        ("4. Full Emo Predator", lambda r: FullEmoPokerAgent(name="Full_Emo_Predator", rng=r)),
    ]

    table_rows = []

    for label, agent_fn in configs:
        print(f"\n[Running {label}] ...")
        # Use fixed seed for exact reproducibility across matches
        rng = random.Random(seed)
        agent = agent_fn(rng)
        # Benchmark opponent: Maniac that frequently applies pressure and induces tilt
        opp_rng = random.Random(seed + 1000)
        opponent = ManiacAgent(name="Maniac_Opponent", rng=opp_rng)

        arena = PokerArena(agent0=agent, agent1=opponent, starting_stack=1000, rng=rng)
        match_result = arena.run_match(num_hands=num_hands)

        m0 = match_result.metrics[0]
        reg_count = match_result.regulation_events_fired
        opp_tilt_detections = match_result.opponent_tilt_detected_count

        table_rows.append({
            "config": label,
            "win_rate_mbb": m0.win_rate_mbb_per_hand,
            "win_rate_bb100": m0.win_rate_bb_per_100,
            "net_chips": m0.net_chips,
            "max_drawdown_bb": m0.max_drawdown_bb,
            "volatility": m0.volatility_bb,
            "sharpe": m0.sharpe_ratio,
            "reg_events": reg_count,
            "opp_tilt_spotted": opp_tilt_detections,
        })

        results_summary[label] = {
            "win_rate_mbb_per_hand": m0.win_rate_mbb_per_hand,
            "win_rate_bb_per_100": m0.win_rate_bb_per_100,
            "net_chips": m0.net_chips,
            "max_drawdown_bb": m0.max_drawdown_bb,
            "max_drawdown_hands": m0.max_drawdown_hands,
            "volatility_bb": m0.volatility_bb,
            "sharpe_ratio": m0.sharpe_ratio,
            "regulation_events_fired": reg_count,
            "opponent_tilt_detected_count": opp_tilt_detections,
        }

    # Print Formatted Results Table
    print("\n" + "=" * 95)
    print(f"{'Configuration':<24} | {'Win Rate (mbb/h)':<16} | {'bb/100':<8} | {'Net Chips':<10} | {'Max DD (BB)':<12} | {'Sharpe':<7} | {'Reg. Events':<11}")
    print("-" * 95)
    for row in table_rows:
        print(
            f"{row['config']:<24} | "
            f"{row['win_rate_mbb']:>16.1f} | "
            f"{row['win_rate_bb100']:>8.1f} | "
            f"{row['net_chips']:>10} | "
            f"{row['max_drawdown_bb']:>12.1f} | "
            f"{row['sharpe']:>7.2f} | "
            f"{row['reg_events']:>11}"
        )
    print("=" * 95)

    # Save to JSON
    output_path = Path(__file__).resolve().parent / "ablation_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\nDetailed ablation data saved to: {output_path}")

    return results_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EmoPoker 4-Way Ablation Benchmark")
    parser.add_argument("--hands", type=int, default=200, help="Number of hands per match")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_ablation(num_hands=args.hands, seed=args.seed)
