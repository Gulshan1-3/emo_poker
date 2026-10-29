"""Large-Scale 10,000 Cards & Hands Evaluation Suite for EmoPoker & OpenPoker."""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.agents.opponent_modeler import FullEmoPokerAgent
from emo_poker.agents.tilted_agent import TiltedAgent
from emo_poker.engine.card import Card
from emo_poker.engine.deck import Deck
from emo_poker.engine.evaluator import (
    HAND_TYPE_NAMES,
    HandType,
    calculate_equity_monte_carlo,
    evaluate_hand,
    evaluate_hand_score,
)
from emo_poker.simulation.arena import PokerArena
from emo_poker.tournaments.competitors import (
    AdaptiveExploiterBot,
    AggroIsolatorBot,
    DeepCFRGTOBot,
)
from emo_poker.tournaments.openpoker_client import OpenPokerWSClient
from emo_poker.utils import load_env

# Theoretical 7-card probabilities in Texas Hold'em
THEORETICAL_7CARD_PROBS = {
    HandType.HIGH_CARD: 0.1741,
    HandType.ONE_PAIR: 0.4382,
    HandType.TWO_PAIR: 0.2350,
    HandType.THREE_OF_A_KIND: 0.0483,
    HandType.STRAIGHT: 0.0462,
    HandType.FLUSH: 0.0303,
    HandType.FULL_HOUSE: 0.0260,
    HandType.FOUR_OF_A_KIND: 0.00168,
    HandType.STRAIGHT_FLUSH: 0.00031,
}


def benchmark_card_evaluator(num_hands: int = 10000) -> Dict[str, Any]:
    """Test A: Evaluate 10,000 7-card hands (70,000 cards) and Monte Carlo equity."""
    print("=" * 85)
    print(f"  PART 1: 10,000 7-CARD HANDS & 70,000 CARDS EVALUATION BENCHMARK")
    print("=" * 85)

    deck = Deck()
    hand_counts = {ht: 0 for ht in HandType}
    cards_evaluated = 0

    t0 = time.time()
    for _ in range(num_hands):
        deck.reset()
        deck.shuffle()
        cards = deck.draw(7)
        cards_evaluated += 7

        score, name = evaluate_hand(cards)
        hand_type = HandType(score[0])
        hand_counts[hand_type] += 1

    t1 = time.time()
    duration = t1 - t0
    hands_per_sec = num_hands / duration
    cards_per_sec = cards_evaluated / duration

    print(f"✓ Evaluated {num_hands:,} hands ({cards_evaluated:,} cards) in {duration:.3f}s")
    print(f"  • Throughput: {hands_per_sec:,.0f} hands/second ({cards_per_sec:,.0f} cards/second)")
    print("\nEmpirical Distribution vs Theoretical Texas Hold'em (7-card):")
    print(f"{'Hand Type':<22} | {'Count':<8} | {'Empirical %':<12} | {'Theoretical %':<14} | {'Diff':<8}")
    print("-" * 75)

    distribution_data = {}
    for ht in sorted(HandType, reverse=True):
        count = hand_counts[ht]
        emp_pct = (count / num_hands) * 100
        theo_pct = THEORETICAL_7CARD_PROBS.get(ht, 0.0) * 100
        diff = emp_pct - theo_pct
        name = HAND_TYPE_NAMES[ht]
        distribution_data[name] = {
            "count": count,
            "empirical_pct": round(emp_pct, 3),
            "theoretical_pct": round(theo_pct, 3),
            "diff_pct": round(diff, 3),
        }
        print(f"{name:<22} | {count:<8} | {emp_pct:>10.2f}% | {theo_pct:>12.2f}% | {diff:>+6.2f}%")

    print("-" * 75)

    # Test B: 1,000 Monte Carlo equity calculations (50,000 simulated runouts)
    print("\nRunning Monte Carlo Equity Stability Benchmark (1,000 boards x 50 rollouts = 50,000 cards)...")
    mc_t0 = time.time()
    for _ in range(1000):
        deck.reset()
        deck.shuffle()
        h0 = deck.draw(2)
        board = deck.draw(3)
        w, t, l = calculate_equity_monte_carlo(h0, board, num_simulations=50)
        assert abs((w + t + l) - 1.0) < 1e-5, "Equity probabilities must sum to 1.0"
        assert 0.0 <= w <= 1.0 and 0.0 <= t <= 1.0 and 0.0 <= l <= 1.0
    mc_t1 = time.time()
    print(f"✓ Completed 1,000 equity rollouts in {mc_t1 - mc_t0:.3f}s (100% numerically stable)")

    return {
        "num_hands": num_hands,
        "cards_evaluated": cards_evaluated,
        "duration_seconds": round(duration, 3),
        "hands_per_second": round(hands_per_sec, 1),
        "cards_per_second": round(cards_per_sec, 1),
        "distribution": distribution_data,
    }


def benchmark_arena_simulation(total_hands: int = 10000, seed: int = 42) -> Dict[str, Any]:
    """Test B: 10,000 Tournament Hands simulation pitting Full_Emo_Predator vs OpenPoker bots."""
    print("\n" + "=" * 85)
    print(f"  PART 2: 10,000-HAND TOURNAMENT BENCHMARK ACROSS OPENPOKER BOTS (Seed={seed})")
    print("=" * 85)

    matchups = [
        ("DeepCFR_GTO_Bot (Equilibrium)", lambda r: DeepCFRGTOBot(name="DeepCFR_GTO_Bot", rng=r, mc_sims=40), total_hands // 4),
        ("Aggro_Isolator_Bot (Aggression)", lambda r: AggroIsolatorBot(name="Aggro_Isolator_Bot", rng=r, mc_sims=35), total_hands // 4),
        ("Adaptive_Exploiter_Bot (Counter)", lambda r: AdaptiveExploiterBot(name="Adaptive_Exploiter_Bot", rng=r, mc_sims=35), total_hands // 4),
        ("Tilted_Agent (Emotional Drift)", lambda r: TiltedAgent(name="Tilted_Agent", rng=r), total_hands // 4),
    ]

    matchup_summaries = []
    total_chips_won = 0
    total_reg_events = 0
    total_opp_tilts = 0

    t_start = time.time()

    for idx, (opp_name, bot_factory, hands_count) in enumerate(matchups, 1):
        print(f"\n[{idx}/4] Simulating {hands_count:,} hands: Full_Emo_Predator vs {opp_name}...")
        rng_hero = random.Random(seed + idx * 100)
        rng_opp = random.Random(seed + idx * 200)

        hero = FullEmoPokerAgent(name="Full_Emo_Predator", rng=rng_hero, mc_sims=40)
        villain = bot_factory(rng_opp)

        arena = PokerArena(
            agent0=hero,
            agent1=villain,
            starting_stack=1000,
            small_blind=5,
            big_blind=10,
            rng=rng_hero,
            snapshot_sims=0,  # Speed optimization for 10k batch
        )

        sub_t0 = time.time()
        res = arena.run_match(num_hands=hands_count)
        sub_t1 = time.time()

        m_hero = res.metrics[0]
        m_opp = res.metrics[1]
        rate_sub = hands_count / (sub_t1 - sub_t0)

        total_chips_won += m_hero.net_chips
        total_reg_events += res.regulation_events_fired
        total_opp_tilts += res.opponent_tilt_detected_count

        summary_entry = {
            "opponent": opp_name,
            "hands": hands_count,
            "hero_net_chips": m_hero.net_chips,
            "hero_win_rate_mbb": round(m_hero.win_rate_mbb_per_hand, 2),
            "hero_win_rate_bb100": round(m_hero.win_rate_bb_per_100, 2),
            "hero_max_drawdown_bb": round(m_hero.max_drawdown_bb, 2),
            "hero_sharpe": round(m_hero.sharpe_ratio, 2),
            "regulation_events": res.regulation_events_fired,
            "opponent_tilt_detected": res.opponent_tilt_detected_count,
            "duration_s": round(sub_t1 - sub_t0, 2),
            "hands_per_sec": round(rate_sub, 1),
        }
        matchup_summaries.append(summary_entry)

        print(
            f"  ✓ Result: Net Chips: {m_hero.net_chips:+d} | Win Rate: {m_hero.win_rate_bb_per_100:+.1f} bb/100 "
            f"({m_hero.win_rate_mbb_per_hand:+.1f} mbb/h) | Max DD: {m_hero.max_drawdown_bb:.1f} BB | Reg Events: {res.regulation_events_fired} ({rate_sub:.1f} hands/s)"
        )

    t_end = time.time()
    total_duration = t_end - t_start
    overall_win_rate_mbb = (total_chips_won / (total_hands * 10)) * 1000
    overall_win_rate_bb100 = (total_chips_won / 10) / (total_hands / 100)

    print("\n" + "=" * 95)
    print(f"  10,000-HAND TOURNAMENT PERFORMANCE SUMMARY")
    print("=" * 95)
    print(f"{'Opponent / Archetype':<35} | {'Hands':<6} | {'Net Chips':<10} | {'bb/100':<8} | {'mbb/hand':<9} | {'Max DD':<7} | {'Reg Events':<10}")
    print("-" * 95)
    for s in matchup_summaries:
        print(
            f"{s['opponent']:<35} | "
            f"{s['hands']:<6} | "
            f"{s['hero_net_chips']:>+10d} | "
            f"{s['hero_win_rate_bb100']:>+8.1f} | "
            f"{s['hero_win_rate_mbb']:>+9.1f} | "
            f"{s['hero_max_drawdown_bb']:>7.1f} | "
            f"{s['regulation_events']:>10d}"
        )
    print("-" * 95)
    print(
        f"{'TOTAL / AGGREGATE (10,000 Hands)':<35} | "
        f"{total_hands:<6} | "
        f"{total_chips_won:>+10d} | "
        f"{overall_win_rate_bb100:>+8.1f} | "
        f"{overall_win_rate_mbb:>+9.1f} | "
        f"{'-':>7} | "
        f"{total_reg_events:>10d}"
    )
    print("=" * 95)
    print(f"Overall Simulation Speed: {total_hands / total_duration:.1f} hands/sec ({total_duration:.1f}s total)")

    return {
        "total_hands": total_hands,
        "total_chips_won": total_chips_won,
        "overall_win_rate_bb100": round(overall_win_rate_bb100, 2),
        "overall_win_rate_mbb": round(overall_win_rate_mbb, 2),
        "total_reg_events": total_reg_events,
        "total_opp_tilts_detected": total_opp_tilts,
        "total_duration_s": round(total_duration, 2),
        "hands_per_second": round(total_hands / total_duration, 1),
        "matchups": matchup_summaries,
    }


def verify_openpoker_environment_and_security() -> Dict[str, Any]:
    """Test C: Rigorous OpenPoker Environment, Git, and Security Checklist Verification."""
    print("\n" + "=" * 85)
    print("  PART 3: OPENPOKER CREDENTIALS & SECURITY VERIFICATION")
    print("=" * 85)

    env_path = PROJECT_ROOT / ".env"
    gitignore_path = PROJECT_ROOT / ".gitignore"

    checks = {}

    # Check 1: .env exists
    checks["env_exists"] = env_path.exists()
    print(f"• .env file exists: {'✓ PASSED' if checks['env_exists'] else '✗ FAILED'}")

    # Check 2: .env permissions (should be 600 or 400)
    if env_path.exists():
        mode = oct(env_path.stat().st_mode & 0o777)
        checks["env_permissions"] = mode
        is_secure = mode in ("0o600", "0o400")
        print(f"• .env file permissions: {mode} ({'✓ SECURE' if is_secure else '⚠ WARNING: non-restrictive'})")
    else:
        checks["env_permissions"] = None

    # Check 3: git check-ignore .env
    git_ignored = False
    try:
        proc = subprocess.run(
            ["git", "check-ignore", ".env"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        git_ignored = proc.returncode == 0
    except Exception as e:
        git_ignored = False
    checks["git_ignored"] = git_ignored
    print(f"• .env ignored by Git: {'✓ PASSED' if git_ignored else '✗ FAILED'}")

    # Check 4: load_env() execution
    load_env()
    key = os.environ.get("OPENPOKER_API_KEY", "")
    has_key = bool(key and key.startswith("ae_"))
    masked_key = f"{key[:7]}...{key[-4:]}" if has_key else "NONE"
    checks["key_loaded"] = has_key
    print(f"• OPENPOKER_API_KEY loaded securely: {'✓ PASSED' if has_key else '✗ FAILED'} (Key fingerprint: {masked_key})")

    # Check 5: OpenPokerWSClient initialization with agent
    dummy_bot = DeepCFRGTOBot(name="TestOpenPokerBot")
    client = OpenPokerWSClient(agent=dummy_bot)
    checks["client_initialized"] = bool(client.api_key == key)
    print(f"• OpenPokerWSClient auto-config: {'✓ PASSED' if checks['client_initialized'] else '✗ FAILED'}")

    # Check 6: Action translation test without live socket
    action_req = {"hole_cards": ["As", "Ks"], "community_cards": ["Qs", "Js", "2d"], "current_bet": 20, "pot": 50}
    action_resp = client._compute_action(action_req)
    checks["action_payload_valid"] = (action_resp.get("type") == "action" and "action" in action_resp)
    print(f"• Action frame synthesis: {'✓ PASSED' if checks['action_payload_valid'] else '✗ FAILED'} (Response: {action_resp})")

    print("=" * 85)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="10,000 Cards and Hands Evaluation Suite")
    parser.add_argument("--hands", type=int, default=10000, help="Total tournament hands to simulate")
    parser.add_argument("--cards", type=int, default=10000, help="Number of 7-card hands to evaluate")
    parser.add_argument("--seed", type=int, default=42, help="Evaluation random seed")
    parser.add_argument("--output", type=str, default="experiments/eval_10k_results.json", help="Output JSON path")
    args = parser.parse_args()

    # 1. Security Check
    sec_results = verify_openpoker_environment_and_security()

    # 2. 10,000 Cards Evaluation
    card_results = benchmark_card_evaluator(num_hands=args.cards)

    # 3. 10,000 Hands Tournament Simulation
    sim_results = benchmark_arena_simulation(total_hands=args.hands, seed=args.seed)

    # Output JSON summary
    out_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "security_verification": sec_results,
        "card_benchmark": card_results,
        "tournament_simulation": sim_results,
    }

    out_file = PROJECT_ROOT / args.output
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    print(f"\n✓ Saved complete 10,000 evaluation metrics to: {out_file}\n")


if __name__ == "__main__":
    main()
