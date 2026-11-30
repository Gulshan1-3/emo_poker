#!/usr/bin/env python3
"""
Interactive 1v1 Heads-Up Poker: Human vs. EmoPoker Predator Agent.
Features real-time ASCII card rendering, stack tracking, bot emotion monitoring,
and live pro reappraisal cognitive regulation.
"""

import os
import sys
import time
import random
from typing import List, Optional, Tuple

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from emo_poker.engine.card import Card, Rank, Suit
from emo_poker.engine.game import Action, ActionType, PokerGame, Street
from emo_poker.engine.evaluator import evaluate_hand
from emo_poker.agents.opponent_modeler import FullEmoPokerAgent


# ANSI Colors
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"
WHITE = "\033[97m"
BG_GREEN = "\033[42m\033[30m"
BG_BLUE = "\033[44m\033[97m"


def card_to_color_str(card: Card) -> str:
    """Format card with red for Hearts/Diamonds, cyan for Spades/Clubs."""
    rank = card.rank.char
    suit_symbol = card.suit.symbol
    if card.suit in (Suit.HEARTS, Suit.DIAMONDS):
        return f"{RED}{BOLD}{rank}{suit_symbol}{RESET}"
    else:
        return f"{CYAN}{BOLD}{rank}{suit_symbol}{RESET}"


def format_cards_art(cards: List[Card], hidden: bool = False) -> str:
    """Render horizontal ASCII playing cards."""
    if not cards:
        return f"{DIM}[ No Community Cards ]{RESET}"

    if hidden:
        lines = [
            "┌───────┐ " * len(cards),
            "│ ░░░░░ │ " * len(cards),
            "│ ░ ? ░ │ " * len(cards),
            "│ ░░░░░ │ " * len(cards),
            "└───────┘ " * len(cards),
        ]
        return "\n".join(lines)

    top = []
    r_top = []
    mid = []
    r_bot = []
    bot = []

    for c in cards:
        color = RED if c.suit in (Suit.HEARTS, Suit.DIAMONDS) else CYAN
        r = c.rank.char
        s = c.suit.symbol
        r_display_l = f"{r} " if len(r) == 1 else r
        r_display_r = f" {r}" if len(r) == 1 else r

        top.append("┌───────┐")
        r_top.append(f"│ {color}{r_display_l}{RESET}    │")
        mid.append(f"│   {color}{s}{RESET}   │")
        r_bot.append(f"│    {color}{r_display_r}{RESET} │")
        bot.append("└───────┘")

    return "\n".join([
        " ".join(top),
        " ".join(r_top),
        " ".join(mid),
        " ".join(r_bot),
        " ".join(bot),
    ])


def render_gauge(value: float, length: int = 10, color: str = YELLOW) -> str:
    """Render a progress gauge bar [▓▓▓░░░░░░░]."""
    clamped = max(0.0, min(1.0, value))
    filled = int(round(clamped * length))
    empty = length - filled
    return f"{color}[{'▓' * filled}{DIM}{'░' * empty}{RESET}{color}]{RESET} {value:.2f}"


class HeadsUpMatchCLI:
    def __init__(self, starting_stack: int = 2000, sb: int = 10, bb: int = 20):
        self.starting_stack = starting_stack
        self.sb = sb
        self.bb = bb
        self.user_name = "You"
        self.bot_name = "EmoPoker_Predator"

        self.agent = FullEmoPokerAgent(name=self.bot_name, mc_sims=40)
        self.agent.player_id = 1  # 0 = Human, 1 = Bot

        self.user_stack = starting_stack
        self.bot_stack = starting_stack
        self.hand_number = 0
        self.button = 0  # Alternates each hand

    def clear_screen(self):
        os.system("clear" if os.name != "nt" else "cls")

    def print_banner(self):
        print(f"{YELLOW}{BOLD}{'=' * 78}{RESET}")
        print(f"{CYAN}{BOLD}   ♠ ♥ ♦ ♣   EMOPOKER HEADS-UP SHOWDOWN: HUMAN vs AI PREDATOR   ♣ ♦ ♥ ♠{RESET}")
        print(f"{DIM}   Affective Poker Engine | Jared Tendler Tilt Ontology | GTO Preflop Defense{RESET}")
        print(f"{YELLOW}{BOLD}{'=' * 78}{RESET}\n")

    def print_table_view(self, game: PokerGame, reveal_bot: bool = False):
        self.clear_screen()
        self.print_banner()

        human = game.players[0]
        bot = game.players[1]
        btn = game.button
        is_human_btn = (btn == 0)

        # Bot Status
        bot_btn_tag = f"{YELLOW}[DEALER/SB]{RESET}" if not is_human_btn else f"{DIM}[BB]{RESET}"
        tilt_str = render_gauge(self.agent.state.tilt, 10, RED if self.agent.state.tilt > 0.4 else YELLOW)
        comp_str = render_gauge(self.agent.state.composure, 10, GREEN)

        print(f"🤖 {BOLD}{self.bot_name}{RESET} {bot_btn_tag}")
        print(f"   Chips: {GREEN}{BOLD}{bot.stack:,}{RESET} | In Pot: {bot.current_bet:,}")
        print(f"   Psychology: Tilt {tilt_str} | Composure {comp_str}")
        if self.agent.range_consolidated:
            print(f"   {MAGENTA}🛡 [Tactical State]: Range Consolidated (Tighter, Bluffs Pruned){RESET}")
        print()

        # Bot cards
        if reveal_bot and bot.hole_cards:
            print(format_cards_art(bot.hole_cards))
            if game.board:
                _, name_b = evaluate_hand(bot.hole_cards + game.board)
                print(f"   {DIM}Holding: {name_b}{RESET}\n")
            else:
                print()
        else:
            print(format_cards_art([Card(Rank.ACE, Suit.SPADES), Card(Rank.ACE, Suit.SPADES)], hidden=True))
            print()

        # Community Board & Pot
        street_name = game.street.name if hasattr(game.street, "name") else str(game.street)
        print(f"─" * 78)
        print(f"  {BOLD}COMMUNITY BOARD{RESET}  ({YELLOW}{street_name}{RESET})   |   {BOLD}MAIN POT: {GREEN}{game.pot:,} chips{RESET}")
        print(f"─" * 78)
        print(format_cards_art(game.board))
        print()

        # Human Status
        human_btn_tag = f"{YELLOW}[DEALER/SB]{RESET}" if is_human_btn else f"{DIM}[BB]{RESET}"
        print(f"👤 {BOLD}{self.user_name}{RESET} {human_btn_tag}")
        print(f"   Chips: {GREEN}{BOLD}{human.stack:,}{RESET} | In Pot: {human.current_bet:,}")
        print()
        print(format_cards_art(human.hole_cards))
        if game.board:
            _, name_h = evaluate_hand(human.hole_cards + game.board)
            print(f"   {BOLD}Your Hand:{RESET} {YELLOW}{name_h}{RESET}")
        print(f"{'─' * 78}")

    def prompt_human_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        curr = game.players[0]
        call_cost = game.current_high_bet - curr.current_bet

        action_map = {}
        idx = 1

        print(f"\n{BOLD}Your turn to act:{RESET}")
        for act in legal_actions:
            if act.action_type == ActionType.FOLD:
                print(f"  {BOLD}[{idx}]{RESET} {RED}Fold{RESET}")
                action_map[str(idx)] = act
                action_map["f"] = act
                idx += 1
            elif act.action_type == ActionType.CHECK:
                print(f"  {BOLD}[{idx}]{RESET} {CYAN}Check{RESET}")
                action_map[str(idx)] = act
                action_map["c"] = act
                action_map["k"] = act
                idx += 1
            elif act.action_type == ActionType.CALL:
                print(f"  {BOLD}[{idx}]{RESET} {GREEN}Call {call_cost:,} chips{RESET}")
                action_map[str(idx)] = act
                action_map["c"] = act
                idx += 1
            elif act.action_type in (ActionType.BET, ActionType.RAISE):
                act_name = "Bet" if game.current_high_bet == 0 else "Raise"
                min_amt = act.amount
                max_amt = curr.current_bet + curr.stack
                print(f"  {BOLD}[{idx}]{RESET} {YELLOW}{act_name}{RESET} (Min: {min_amt:,}, Max: {max_amt:,})")
                action_map[str(idx)] = act
                action_map["r"] = act
                action_map["b"] = act
                idx += 1
            elif act.action_type == ActionType.ALL_IN:
                print(f"  {BOLD}[{idx}]{RESET} {MAGENTA}{BOLD}All-in ({act.amount:,} total chips){RESET}")
                action_map[str(idx)] = act
                action_map["a"] = act
                idx += 1

        while True:
            choice = input(f"\n{BOLD}Select action ({'/'.join(action_map.keys())}): {RESET}").strip().lower()
            if choice in action_map:
                chosen = action_map[choice]
                if chosen.action_type in (ActionType.BET, ActionType.RAISE):
                    min_amt = chosen.amount
                    max_amt = curr.current_bet + curr.stack
                    while True:
                        amt_str = input(f"Enter {chosen.action_type.name} total amount [{min_amt} - {max_amt}] (default: {min_amt}): ").strip()
                        if not amt_str:
                            return Action(chosen.action_type, min_amt)
                        try:
                            val = int(amt_str)
                            if min_amt <= val <= max_amt:
                                if val == max_amt:
                                    return Action(ActionType.ALL_IN, val)
                                return Action(chosen.action_type, val)
                            else:
                                print(f"{RED}Amount must be between {min_amt} and {max_amt}!{RESET}")
                        except ValueError:
                            print(f"{RED}Please enter a valid integer!{RESET}")
                return chosen
            print(f"{RED}Invalid selection. Choose from the available options.{RESET}")

    def play_hand(self):
        self.hand_number += 1
        self.button = (self.button + 1) % 2  # Alternate button

        game = PokerGame(
            player_names=(self.user_name, self.bot_name),
            starting_stacks=(self.user_stack, self.bot_stack),
            small_blind=self.sb,
            big_blind=self.bb,
            snapshot_sims=30,
        )
        game.start_new_hand(button=self.button)

        print(f"\n{YELLOW}{BOLD}Starting Hand #{self.hand_number}...{RESET}")
        time.sleep(0.7)

        while not game.is_hand_over():
            curr_idx = game.current_player_idx
            legal = game.get_legal_actions()

            if not legal:
                break

            self.print_table_view(game)

            if curr_idx == 0:
                # Human player
                action = self.prompt_human_action(game, legal)
                game.step(action)
            else:
                # Bot player
                print(f"\n🤖 {BOLD}{self.bot_name}{RESET} is deliberating...", flush=True)
                time.sleep(random.uniform(0.6, 1.2))

                # Position for bot in heads-up
                pos = "BTN" if game.button == 1 else "BB"
                action = self.agent.select_action(game, legal, num_opponents=1, position=pos)

                act_desc = f"{action.action_type.name}"
                if action.amount > 0 and action.action_type in (ActionType.BET, ActionType.RAISE, ActionType.ALL_IN):
                    act_desc += f" to {action.amount:,}"
                elif action.action_type == ActionType.CALL:
                    to_call = game.current_high_bet - game.players[1].current_bet
                    act_desc += f" {to_call:,}"

                print(f"🤖 {BOLD}{self.bot_name}{RESET} chooses: {YELLOW}{BOLD}{act_desc}{RESET}")
                time.sleep(1.0)
                game.step(action)

        # Showdown & Result
        summary = game._finalize_hand()
        self.print_table_view(game, reveal_bot=True)

        # Process observation in bot's emotion regulator
        if hasattr(self.agent, "observe_hand_result"):
            setattr(summary, "opp_name", self.user_name)
            self.agent.observe_hand_result(summary)

        # Announce Outcome
        print(f"\n{'=' * 78}")
        p0_profit = summary.chip_deltas.get(0, 0)
        p1_profit = summary.chip_deltas.get(1, 0)

        if 0 in summary.winners and 1 in summary.winners:
            print(f"🤝 {BOLD}SPLIT POT!{RESET} Both players receive {game.pot // 2:,} chips.")
        elif 0 in summary.winners:
            h_name = summary.hand_names.get(0, "")
            name_str = f" ({h_name})" if h_name else ""
            print(f"🏆 {GREEN}{BOLD}YOU WIN!{RESET} Scooped {p0_profit:+,} chips{name_str}!")
        else:
            h_name = summary.hand_names.get(1, "")
            name_str = f" ({h_name})" if h_name else ""
            print(f"💀 {RED}{BOLD}{self.bot_name} WINS!{RESET} Took {abs(p0_profit):,} chips{name_str}.")

        # Display Bot's Internal Pro Reappraisal
        rep = getattr(self.agent, "last_regulation_report", None)
        if rep and rep.applied:
            print(f"\n🧠 {MAGENTA}{BOLD}[Bot Inner Monologue / Pro Reappraisal]:{RESET}")
            print(f"   \"{rep.mental_dialogue}\"")
            print(f"   🛡 {DIM}Tactical Adjustment: {rep.tactical_modifier}{RESET}")

        # Update persistent stacks
        self.user_stack = game.players[0].stack
        self.bot_stack = game.players[1].stack

        print(f"{'=' * 78}")
        print(f"Current Chip Counts -> {BOLD}You:{RESET} {GREEN}{self.user_stack:,}{RESET} | {BOLD}{self.bot_name}:{RESET} {GREEN}{self.bot_stack:,}{RESET}")

        if self.user_stack == 0:
            print(f"\n💸 {RED}{BOLD}YOU ARE BUSTED!{RESET} {self.bot_name} has stacked you.")
            return False
        elif self.bot_stack == 0:
            print(f"\n👑 {YELLOW}{BOLD}CONGRATULATIONS! YOU BUSTED THE AI!{RESET}")
            return False

        return True

    def start(self):
        self.clear_screen()
        self.print_banner()
        print(f"Match Setup:")
        print(f" • Starting Stacks: {self.starting_stack:,} chips each")
        print(f" • Blinds: {self.sb}/{self.bb} (No-Limit Texas Hold'em)")
        print(f" • Opponent: {self.bot_name} (Adaptive Affective AI)")
        print(f"\nPress Enter to deal the first hand...")
        input()

        while True:
            cont = self.play_hand()
            if not cont:
                rematch = input("\nPlay a rematch? [Y/n]: ").strip().lower()
                if rematch in ("", "y", "yes"):
                    self.user_stack = self.starting_stack
                    self.bot_stack = self.starting_stack
                    self.hand_number = 0
                    continue
                else:
                    print(f"\nThanks for playing against {self.bot_name}! Good game!\n")
                    break

            cmd = input(f"\nPress {BOLD}[Enter]{RESET} for next hand, or type {BOLD}'q'{RESET} to quit: ").strip().lower()
            if cmd == "q":
                print(f"\nSession saved. Final chips: You {self.user_stack:,} | Bot {self.bot_stack:,}\n")
                break


def main():
    cli = HeadsUpMatchCLI(starting_stack=2000, sb=10, bb=20)
    try:
        cli.start()
    except (KeyboardInterrupt, EOFError):
        print("\n\n• Match stopped by user. Goodbye!")


if __name__ == "__main__":
    main()
