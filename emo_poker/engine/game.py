"""Heads-Up No-Limit Texas Hold'em Game Engine and State Machine."""

import random
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

from emo_poker.engine.card import Card
from emo_poker.engine.deck import Deck
from emo_poker.engine.evaluator import (
    calculate_equity_monte_carlo,
    compare_hands,
    evaluate_hand,
)


class Street(IntEnum):
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3
    SHOWDOWN = 4
    FINISHED = 5


class ActionType(str, Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all_in"


@dataclass
class Action:
    action_type: ActionType
    amount: int = 0  # Total amount contributed to the pot this street

    def __repr__(self) -> str:
        if self.amount > 0:
            return f"{self.action_type.value}({self.amount})"
        return self.action_type.value


@dataclass
class PlayerState:
    player_id: int
    name: str
    stack: int
    current_bet: int = 0  # Current round bet
    total_invested: int = 0  # Total chips in pot across all rounds
    hole_cards: List[Card] = field(default_factory=list)
    is_folded: bool = False
    is_all_in: bool = False

    def reset_for_hand(self) -> None:
        self.current_bet = 0
        self.total_invested = 0
        self.hole_cards = []
        self.is_folded = False
        self.is_all_in = False


@dataclass
class EquitySnapshot:
    street: Street
    p0_equity: float
    p1_equity: float
    board_state: List[Card]


@dataclass
class HandSummary:
    hand_id: int
    winners: List[int]
    pot_size: int
    chip_deltas: Dict[int, int]
    board: List[Card]
    player_cards: Dict[int, List[Card]]
    showdown_occurred: bool
    hand_names: Dict[int, str]
    equity_snapshots: List[EquitySnapshot]
    action_history: List[Tuple[Street, int, Action]]


class PokerGame:
    """Heads-Up No-Limit Texas Hold'em Engine (2 Players)."""

    def __init__(
        self,
        player_names: Tuple[str, str] = ("Player 0", "Player 1"),
        starting_stacks: Tuple[int, int] = (1000, 1000),
        small_blind: int = 5,
        big_blind: int = 10,
        rng: Optional[random.Random] = None,
        snapshot_sims: int = 50,
    ):
        self.rng = rng or random.Random()
        self.snapshot_sims = snapshot_sims
        self.players = [
            PlayerState(player_id=0, name=player_names[0], stack=starting_stacks[0]),
            PlayerState(player_id=1, name=player_names[1], stack=starting_stacks[1]),
        ]
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.button: int = 0  # 0 or 1
        self.deck = Deck(self.rng)

        # Game state variables
        self.hand_id: int = 0
        self.street: Street = Street.PREFLOP
        self.board: List[Card] = []
        self.pot: int = 0
        self.current_player_idx: int = 0
        self.current_high_bet: int = 0
        self.min_raise: int = big_blind
        self.action_history: List[Tuple[Street, int, Action]] = []
        self.equity_snapshots: List[EquitySnapshot] = []
        self.street_actions_count: int = 0

    def start_new_hand(self, button: Optional[int] = None) -> None:
        """Start a new hand, post blinds, deal cards."""
        self.hand_id += 1
        self.street = Street.PREFLOP
        self.board = []
        self.pot = 0
        self.action_history = []
        self.equity_snapshots = []
        self.street_actions_count = 0

        # Alternate button if not specified
        if button is not None:
            self.button = button
        else:
            self.button = (self.button + 1) % 2

        self.deck.reset()
        self.deck.shuffle()

        # Reset player state
        for p in self.players:
            p.reset_for_hand()

        # Deal 2 hole cards to each player
        for p in self.players:
            p.hole_cards = self.deck.draw(2)

        # In Heads-Up: Button posts Small Blind, Other player posts Big Blind
        sb_player = self.players[self.button]
        bb_player = self.players[1 - self.button]

        sb_amount = min(self.small_blind, sb_player.stack)
        bb_amount = min(self.big_blind, bb_player.stack)

        self._post_bet(sb_player, sb_amount)
        self._post_bet(bb_player, bb_amount)

        self.current_high_bet = bb_amount
        self.min_raise = self.big_blind

        # In Heads-Up preflop, Button (SB) acts first
        self.current_player_idx = self.button

        # Take initial preflop equity snapshot
        self._record_equity_snapshot()

    def _post_bet(self, player: PlayerState, amount: int) -> None:
        player.stack -= amount
        player.current_bet += amount
        player.total_invested += amount
        self.pot += amount
        if player.stack == 0:
            player.is_all_in = True

    def _record_equity_snapshot(self) -> None:
        # Quick equity evaluation for telemetry / bad beat detection
        if self.snapshot_sims <= 0 or not self.players[0].hole_cards or not self.players[1].hole_cards:
            return
        e0, _, _ = calculate_equity_monte_carlo(
            self.players[0].hole_cards,
            self.board,
            self.players[1].hole_cards,
            num_simulations=self.snapshot_sims,
            rng=self.rng,
        )
        self.equity_snapshots.append(
            EquitySnapshot(
                street=self.street,
                p0_equity=e0,
                p1_equity=1.0 - e0,
                board_state=list(self.board),
            )
        )

    def get_legal_actions(self) -> List[Action]:
        """Return legal actions for current player."""
        if self.is_hand_over():
            return []

        curr = self.players[self.current_player_idx]
        opp = self.players[1 - self.current_player_idx]

        if curr.is_all_in or curr.is_folded:
            return []

        actions: List[Action] = []
        call_cost = self.current_high_bet - curr.current_bet

        # Fold is always legal if facing a bet
        if call_cost > 0:
            actions.append(Action(ActionType.FOLD))

        # Check is legal if no bet to call
        if call_cost == 0:
            actions.append(Action(ActionType.CHECK))

        # Call is legal if facing a bet
        if call_cost > 0:
            actual_call = min(call_cost, curr.stack)
            # If call commits entire stack, it's effectively an all-in call
            actions.append(Action(ActionType.CALL, curr.current_bet + actual_call))

        # Bet / Raise logic
        # In Heads-Up, you cannot bet or raise if opponent is already all-in
        if not opp.is_all_in and curr.stack > call_cost:
            # Player can raise/bet
            if self.current_high_bet == 0:
                # Open bet: min is big blind, max is all-in
                min_bet = min(self.min_raise, curr.stack)
                actions.append(Action(ActionType.BET, min_bet))
                # Pot-sized or 3x options can be represented, or ALL_IN
                if curr.stack > min_bet:
                    actions.append(Action(ActionType.ALL_IN, curr.current_bet + curr.stack))
            else:
                # Facing a bet: raise min is current_high_bet + min_raise
                min_total_raise = self.current_high_bet + self.min_raise
                if curr.current_bet + curr.stack >= min_total_raise:
                    actions.append(Action(ActionType.RAISE, min_total_raise))
                # All in raise
                all_in_total = curr.current_bet + curr.stack
                if all_in_total > self.current_high_bet:
                    if not any(a.action_type == ActionType.ALL_IN for a in actions):
                        actions.append(Action(ActionType.ALL_IN, all_in_total))

        return actions

    def step(self, action: Action) -> Optional[HandSummary]:
        """Execute action for current player and advance game state."""
        curr = self.players[self.current_player_idx]
        opp = self.players[1 - self.current_player_idx]

        self.action_history.append((self.street, self.current_player_idx, action))
        self.street_actions_count += 1

        if action.action_type == ActionType.FOLD:
            curr.is_folded = True
            self.street = Street.FINISHED
            return self._finalize_hand()

        elif action.action_type == ActionType.CHECK:
            pass

        elif action.action_type == ActionType.CALL:
            add_amount = action.amount - curr.current_bet
            self._post_bet(curr, add_amount)

        elif action.action_type in (ActionType.BET, ActionType.RAISE, ActionType.ALL_IN):
            add_amount = action.amount - curr.current_bet
            raise_diff = action.amount - self.current_high_bet
            if raise_diff > self.min_raise:
                self.min_raise = raise_diff
            self.current_high_bet = action.amount
            self._post_bet(curr, add_amount)

        # Check if round/street is complete
        if self._is_street_complete():
            if self.street == Street.RIVER or curr.is_all_in or opp.is_all_in:
                # If someone is all-in, deal out remaining board and go to showdown
                if curr.is_all_in or opp.is_all_in:
                    self._deal_remaining_runout()
                self.street = Street.SHOWDOWN
                return self._finalize_hand()
            else:
                self._advance_street()
        else:
            # Switch to other player
            self.current_player_idx = 1 - self.current_player_idx

        return None

    def _is_street_complete(self) -> bool:
        """A betting round is complete when both active players have acted and matched bets."""
        p0, p1 = self.players[0], self.players[1]

        # If one folded, hand is done
        if p0.is_folded or p1.is_folded:
            return True

        # If both all-in, street complete
        if p0.is_all_in and p1.is_all_in:
            return True

        # If one is all in and the other has acted/called
        if p0.is_all_in and p1.current_bet >= p0.current_bet:
            return True
        if p1.is_all_in and p0.current_bet >= p1.current_bet:
            return True

        # Both have had a chance to act (at least 2 actions or BB option checked preflop)
        if self.street_actions_count >= 2 and p0.current_bet == p1.current_bet:
            return True

        return False

    def _advance_street(self) -> None:
        """Advance to next street (Deal Flop, Turn, or River)."""
        # Reset street bets
        for p in self.players:
            p.current_bet = 0
        self.current_high_bet = 0
        self.min_raise = self.big_blind
        self.street_actions_count = 0

        self.street = Street(int(self.street) + 1)

        if self.street == Street.FLOP:
            self.deck.draw(1)  # Burn card
            self.board.extend(self.deck.draw(3))
        elif self.street in (Street.TURN, Street.RIVER):
            self.deck.draw(1)  # Burn card
            self.board.extend(self.deck.draw(1))

        self._record_equity_snapshot()

        # In Heads-Up postflop, Big Blind (non-button) acts first
        self.current_player_idx = 1 - self.button

    def _deal_remaining_runout(self) -> None:
        """Deal out board until 5 community cards are present (e.g. after all-in)."""
        while len(self.board) < 5:
            if len(self.board) == 0:
                self.deck.draw(1)
                self.board.extend(self.deck.draw(3))
            else:
                self.deck.draw(1)
                self.board.extend(self.deck.draw(1))
            self._record_equity_snapshot()

    def _finalize_hand(self) -> HandSummary:
        """Determine winners, distribute pot, and calculate summary."""
        p0, p1 = self.players[0], self.players[1]
        winners: List[int] = []
        hand_names: Dict[int, str] = {}
        showdown_occurred = False

        if p0.is_folded:
            winners = [1]
        elif p1.is_folded:
            winners = [0]
        else:
            showdown_occurred = True
            s0, name0 = evaluate_hand(p0.hole_cards + self.board)
            s1, name1 = evaluate_hand(p1.hole_cards + self.board)
            hand_names[0] = name0
            hand_names[1] = name1

            cmp = compare_hands(p0.hole_cards + self.board, p1.hole_cards + self.board)
            if cmp == 1:
                winners = [0]
            elif cmp == -1:
                winners = [1]
            else:
                winners = [0, 1]  # Split pot

        # Award chips
        chip_deltas: Dict[int, int] = {0: -p0.total_invested, 1: -p1.total_invested}

        if len(winners) == 1:
            win_id = winners[0]
            self.players[win_id].stack += self.pot
            chip_deltas[win_id] += self.pot
        else:
            # Split pot
            half = self.pot // 2
            p0.stack += half
            p1.stack += (self.pot - half)
            chip_deltas[0] += half
            chip_deltas[1] += (self.pot - half)

        summary = HandSummary(
            hand_id=self.hand_id,
            winners=winners,
            pot_size=self.pot,
            chip_deltas=chip_deltas,
            board=list(self.board),
            player_cards={0: list(p0.hole_cards), 1: list(p1.hole_cards)},
            showdown_occurred=showdown_occurred,
            hand_names=hand_names,
            equity_snapshots=self.equity_snapshots,
            action_history=list(self.action_history),
        )
        return summary

    def is_hand_over(self) -> bool:
        return self.street in (Street.FINISHED, Street.SHOWDOWN)
