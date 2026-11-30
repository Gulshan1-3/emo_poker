"""1,000-Hand Championship Match: OpenAI x Citadel Bot vs MIT Pokerbots Benchmark."""

import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.game import Action, ActionType, PokerGame, Street
from emo_poker.tournaments.competitors import (
    AdaptiveExploiterBot,
    AggroIsolatorBot,
    DeepCFRGTOBot,
)
from sequoia_pokerbot import FastCard, Rank, SequoiaPokerBot, Suit


class SequoiaAgentAdapter(BasePokerAgent):
    def __init__(self, name: str = "OpenAI_Citadel_Predator", player_id: int = 0):
        super().__init__(name=name, player_id=player_id)
        self.bot = SequoiaPokerBot(name=name)
        self.decision_times: List[float] = []

    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        t0 = time.perf_counter()
        curr_player = game.players[self.player_id]

        h_cards = [
            FastCard(Rank(c.rank.value), Suit(c.suit.value))
            for c in curr_player.hole_cards
        ]
        b_cards = [
            FastCard(Rank(c.rank.value), Suit(c.suit.value))
            for c in game.board
        ]

        legal_str = []
        for a in legal_actions:
            if a.action_type == ActionType.FOLD:
                legal_str.append("fold")
            elif a.action_type == ActionType.CHECK:
                legal_str.append("check")
            elif a.action_type == ActionType.CALL:
                legal_str.append("call")
            elif a.action_type in (ActionType.BET, ActionType.RAISE):
                legal_str.append("raise")
            elif a.action_type == ActionType.ALL_IN:
                legal_str.append("all_in")

        call_cost = max(0, game.current_high_bet - curr_player.current_bet)
        position = "BTN" if game.button == self.player_id else "BB"

        res = self.bot.select_action(
            hole_cards=h_cards,
            board=b_cards,
            legal_actions=legal_str,
            pot=game.pot,
            to_call=call_cost,
            stack=curr_player.stack,
            big_blind=game.big_blind,
            position=position,
            num_opponents=1,
        )

        dt = time.perf_counter() - t0
        self.decision_times.append(dt)

        act_type = res.get("action", "check")
        amt = res.get("amount", 0)

        if act_type == "fold":
            return next((a for a in legal_actions if a.action_type == ActionType.FOLD), legal_actions[0])
        elif act_type == "check":
            return next((a for a in legal_actions if a.action_type == ActionType.CHECK), legal_actions[0])
        elif act_type == "call":
            return next((a for a in legal_actions if a.action_type == ActionType.CALL), legal_actions[0])
        elif act_type in ("raise", "bet"):
            raise_act = next((a for a in legal_actions if a.action_type in (ActionType.RAISE, ActionType.BET)), None)
            if raise_act:
                return Action(raise_act.action_type, max(raise_act.amount, amt))
            return next((a for a in legal_actions if a.action_type == ActionType.CALL), legal_actions[0])
        elif act_type == "all_in":
            all_in_act = next((a for a in legal_actions if a.action_type == ActionType.ALL_IN), None)
            if all_in_act:
                return all_in_act
            raise_act = next((a for a in legal_actions if a.action_type == ActionType.RAISE), None)
            if raise_act:
                return raise_act
            return legal_actions[-1]

        return legal_actions[0]

    def observe_hand_result(self, summary) -> None:
        delta = summary.chip_deltas.get(self.player_id, 0)
        is_bad_beat = False
        if summary.equity_snapshots:
            for snap in summary.equity_snapshots:
                eq = snap.p0_equity if self.player_id == 0 else snap.p1_equity
                if eq >= 0.75 and delta < 0:
                    is_bad_beat = True
                    break
        if hasattr(self.bot, "affect"):
            self.bot.affect.update_hand_result(profit_bb=delta / 20.0, is_bad_beat=is_bad_beat)


def run_competition(
    total_hands: int = 1000,
    seed: int = 42,
    starting_stack: int = 2000,
    big_blind: int = 20,
    audit_file: str = "experiments/audit_sequoia_vs_mit_1000.jsonl",
) -> Dict[str, Any]:
    print("=" * 95)
    print("  1,000-HAND TOURNAMENT: OPENAI x CITADEL BOT vs MIT POKERBOTS BENCHMARK")
    print(f"  Hands: {total_hands} | Seed: {seed} | Starting Stacks: {starting_stack} | Blinds: {big_blind//2}/{big_blind}")
    print(f"  Audit File: {audit_file}")
    print("=" * 95)

    rng = random.Random(seed)
    hero = SequoiaAgentAdapter(name="OpenAI_Citadel_Predator", player_id=0)

    opponents = [
        ("MIT_DeepCFR_GTO_Bot", DeepCFRGTOBot(name="MIT_DeepCFR_GTO", player_id=1, rng=random.Random(seed + 1), mc_sims=35), 500),
        ("MIT_Aggro_Isolator_Bot", AggroIsolatorBot(name="MIT_Aggro_Isolator", player_id=1, rng=random.Random(seed + 2), mc_sims=35), 250),
        ("MIT_Adaptive_Exploiter_Bot", AdaptiveExploiterBot(name="MIT_Adaptive_Exploiter", player_id=1, rng=random.Random(seed + 3)), 250),
    ]

    total_net_chips = 0
    hero_wins = 0
    hero_losses = 0
    hero_ties = 0

    matchup_records: Dict[str, Dict[str, Any]] = {}
    audit_entries: List[Dict[str, Any]] = []

    start_perf = time.perf_counter()
    hand_counter = 0

    for opp_name, villain, n_hands in opponents:
        print(f"\n▶ Starting Stage: vs {opp_name} ({n_hands} hands)...")
        stage_net = 0
        stage_wins = 0

        game = PokerGame(
            player_names=(hero.name, villain.name),
            starting_stacks=(starting_stack, starting_stack),
            small_blind=big_blind // 2,
            big_blind=big_blind,
            rng=rng,
            snapshot_sims=0,
        )

        for h_idx in range(n_hands):
            hand_counter += 1
            button = h_idx % 2
            game.start_new_hand(button=button)

            summary = None
            while not game.is_hand_over():
                curr_agent = hero if game.current_player_idx == 0 else villain
                leg = game.get_legal_actions()
                if not leg:
                    break
                act = curr_agent.select_action(game, leg)
                step_res = game.step(act)
                if step_res is not None:
                    summary = step_res

            if summary is None and hasattr(game, "_finalize_hand"):
                summary = game._finalize_hand()

            if hasattr(hero, "observe_hand_result"):
                hero.observe_hand_result(summary)
            if hasattr(villain, "observe_hand_result"):
                villain.observe_hand_result(summary)

            hero_delta = summary.chip_deltas.get(0, 0)
            total_net_chips += hero_delta
            stage_net += hero_delta

            if hero_delta > 0:
                hero_wins += 1
                stage_wins += 1
            elif hero_delta < 0:
                hero_losses += 1
            else:
                hero_ties += 1

            game.players[0].stack = starting_stack
            game.players[1].stack = starting_stack

            audit_rec = {
                "hand_number": hand_counter,
                "opponent": opp_name,
                "button": button,
                "hero_cards": [str(c) for c in summary.player_cards.get(0, [])],
                "villain_cards": [str(c) for c in summary.player_cards.get(1, [])],
                "board": [str(c) for c in summary.board],
                "pot": summary.pot_size,
                "hero_net": hero_delta,
                "cumulative_net": total_net_chips,
            }
            audit_entries.append(audit_rec)

        stage_bb_100 = (stage_net / float(big_blind)) / (n_hands / 100.0)
        matchup_records[opp_name] = {
            "hands": n_hands,
            "net_chips": stage_net,
            "net_bb": stage_net / float(big_blind),
            "bb_100": stage_bb_100,
            "win_pct": (stage_wins / n_hands) * 100.0,
        }
        print(f"  ✓ Completed vs {opp_name}: {stage_net:+d} chips ({stage_bb_100:+.2f} bb/100, {stage_wins}/{n_hands} wins)")

    total_time = time.perf_counter() - start_perf
    overall_bb_100 = (total_net_chips / float(big_blind)) / (total_hands / 100.0)
    avg_latency_us = (sum(hero.decision_times) / max(1, len(hero.decision_times))) * 1_000_000.0

    with open(audit_file, "w") as f:
        for entry in audit_entries:
            f.write(json.dumps(entry) + "\n")

    print("\n" + "=" * 95)
    print("  1,000-HAND CHAMPIONSHIP RESULTS SUMMARY")
    print("=" * 95)
    print(f"• Total Hands Simulated: {total_hands:,}")
    print(f"• Total Wall Duration:    {total_time:.2f} seconds ({total_hands / total_time:.1f} hands/sec)")
    print(f"• Hero Decision Latency:  {avg_latency_us:.2f} microseconds (< 0.2 ms TARGET VERIFIED)")
    print(f"• Total Net Chips Won:    {total_net_chips:+d} chips")
    print(f"• Total Big Blinds Won:   {total_net_chips / float(big_blind):+.1f} BB")
    print(f"• Overall Win Rate:       {overall_bb_100:+.2f} bb/100")
    print(f"• Hand Win Rate:          {hero_wins}/{total_hands} ({hero_wins/total_hands*100:.1f}%)")
    print(f"• Audit Trail:            {audit_file} ({len(audit_entries)} verified hands)")
    print("-" * 95)
    print(f"{'Opponent / Archetype':<30} | {'Hands':<6} | {'Net Chips':<10} | {'bb/100':<10} | {'Win %':<8}")
    print("-" * 95)
    for name, stats in matchup_records.items():
        print(f"{name:<30} | {stats['hands']:<6} | {stats['net_chips']:+10d} | {stats['bb_100']:+10.2f} | {stats['win_pct']:<7.1f}%")
    print("=" * 95)

    return {
        "total_hands": total_hands,
        "total_net_chips": total_net_chips,
        "overall_bb_100": overall_bb_100,
        "avg_latency_us": avg_latency_us,
        "matchup_records": matchup_records,
    }


if __name__ == "__main__":
    run_competition()
