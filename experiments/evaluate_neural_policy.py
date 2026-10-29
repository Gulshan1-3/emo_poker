"""Evaluation and Benchmarking Script for Neural Poker Policies."""

import argparse
import random
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.agents.archetypes import CallingStationAgent, ManiacAgent
from emo_poker.agents.gto_heuristic import GTOHeuristicAgent
from emo_poker.agents.neural_agent import NeuralPokerAgent
from emo_poker.neural.network import AffectiveActorCriticNetwork
from emo_poker.simulation.arena import PokerArena


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EmoPoker Neural Policy")
    parser.add_argument("--eval-hands", type=int, default=150, help="Number of evaluation hands per match")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "data" / "checkpoints" / "emo_policy_latest.pt"),
        help="Path to neural weights checkpoint",
    )
    parser.add_argument("--seed", type=int, default=42, help="Evaluation seed")
    args = parser.parse_args()

    print("=" * 85)
    print(f"  EMO-POKER NEURAL POLICY EVALUATION ({args.eval_hands} hands, Seed={args.seed})")
    print("=" * 85)

    network = AffectiveActorCriticNetwork()
    chk = Path(args.checkpoint)
    if chk.exists():
        print(f"• Loading trained checkpoint from: {chk}")
        network.load_checkpoint(chk)
    else:
        print("• Notice: Checkpoint not found, evaluating fresh initialized policy.")

    configs = [
        (
            "1. Neural + Affective Conditioning",
            lambda: NeuralPokerAgent(
                name="Neural_Conditioned",
                network=network,
                use_affective_conditioning=True,
                use_regulation=True,
            ),
        ),
        (
            "2. Neural Ablated (Cold / No Affect)",
            lambda: NeuralPokerAgent(
                name="Neural_Ablated",
                network=network,
                use_affective_conditioning=False,
                use_regulation=False,
            ),
        ),
        (
            "3. GTO Heuristic Baseline",
            lambda: GTOHeuristicAgent(name="GTO_Baseline", rng=random.Random(args.seed)),
        ),
    ]

    results = []

    for label, agent_fn in configs:
        print(f"\n[Evaluating {label}] ...")
        rng = random.Random(args.seed)
        agent = agent_fn()
        opp_rng = random.Random(args.seed + 2000)
        opponent = ManiacAgent(name="Maniac_Opponent", rng=opp_rng)

        arena = PokerArena(agent0=agent, agent1=opponent, starting_stack=1000, rng=rng)
        match_result = arena.run_match(num_hands=args.eval_hands)

        m0 = match_result.metrics[0]
        results.append({
            "config": label,
            "win_rate_mbb": m0.win_rate_mbb_per_hand,
            "win_rate_bb100": m0.win_rate_bb_per_100,
            "net_chips": m0.net_chips,
            "max_drawdown_bb": m0.max_drawdown_bb,
            "volatility": m0.volatility_bb,
            "sharpe": m0.sharpe_ratio,
            "reg_events": match_result.regulation_events_fired,
        })

    # Print Formatted Comparison Table
    print("\n" + "=" * 95)
    print(f"{'Configuration':<35} | {'Win Rate (mbb/h)':<16} | {'bb/100':<8} | {'Net Chips':<10} | {'Max DD (BB)':<12} | {'Sharpe':<7}")
    print("-" * 95)
    for row in results:
        print(
            f"{row['config']:<35} | "
            f"{row['win_rate_mbb']:>16.1f} | "
            f"{row['win_rate_bb100']:>8.1f} | "
            f"{row['net_chips']:>10} | "
            f"{row['max_drawdown_bb']:>12.1f} | "
            f"{row['sharpe']:>7.2f}"
        )
    print("=" * 95)


if __name__ == "__main__":
    main()
