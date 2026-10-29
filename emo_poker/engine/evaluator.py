"""Hand evaluation and Monte Carlo equity estimation for Texas Hold'em."""

import itertools
import random
from collections import Counter
from enum import IntEnum
from typing import List, Optional, Sequence, Tuple

from emo_poker.engine.card import Card, Rank, Suit


class HandType(IntEnum):
    HIGH_CARD = 0
    ONE_PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8


HAND_TYPE_NAMES = {
    HandType.HIGH_CARD: "High Card",
    HandType.ONE_PAIR: "One Pair",
    HandType.TWO_PAIR: "Two Pair",
    HandType.THREE_OF_A_KIND: "Three of a Kind",
    HandType.STRAIGHT: "Straight",
    HandType.FLUSH: "Flush",
    HandType.FULL_HOUSE: "Full House",
    HandType.FOUR_OF_A_KIND: "Four of a Kind",
    HandType.STRAIGHT_FLUSH: "Straight Flush",
}


def _evaluate_5_cards(cards: Sequence[Card]) -> Tuple[int, ...]:
    """Score an exact 5-card poker hand.
    Returns a comparable tuple: (HandType, tiebreakers...).
    """
    ranks = sorted([int(c.rank) for c in cards], reverse=True)
    suits = [c.suit for c in cards]
    is_flush = (len(set(suits)) == 1)

    # Check for straight
    is_straight = False
    straight_high = 0
    unique_ranks = sorted(list(set(ranks)), reverse=True)
    if len(unique_ranks) == 5:
        # Check standard 5-card sequence
        if unique_ranks[0] - unique_ranks[4] == 4:
            is_straight = True
            straight_high = unique_ranks[0]
        # Check Ace-low straight (5-4-3-2-A)
        elif unique_ranks == [14, 5, 4, 3, 2]:
            is_straight = True
            straight_high = 5

    if is_flush and is_straight:
        return (HandType.STRAIGHT_FLUSH, straight_high)

    counts = Counter(ranks)
    # Order by frequency (descending), then by rank value (descending)
    grouped = sorted(counts.items(), key=lambda x: (x[1], x[0]), reverse=True)
    freqs = [count for _, count in grouped]
    grouped_ranks = [rank for rank, _ in grouped]

    if freqs == [4, 1]:
        return (HandType.FOUR_OF_A_KIND, grouped_ranks[0], grouped_ranks[1])

    if freqs == [3, 2]:
        return (HandType.FULL_HOUSE, grouped_ranks[0], grouped_ranks[1])

    if is_flush:
        return (HandType.FLUSH, *ranks)

    if is_straight:
        return (HandType.STRAIGHT, straight_high)

    if freqs == [3, 1, 1]:
        return (HandType.THREE_OF_A_KIND, grouped_ranks[0], grouped_ranks[1], grouped_ranks[2])

    if freqs == [2, 2, 1]:
        return (HandType.TWO_PAIR, grouped_ranks[0], grouped_ranks[1], grouped_ranks[2])

    if freqs == [2, 1, 1, 1]:
        return (HandType.ONE_PAIR, grouped_ranks[0], grouped_ranks[1], grouped_ranks[2], grouped_ranks[3])

    return (HandType.HIGH_CARD, *ranks)


def evaluate_hand(cards: Sequence[Card]) -> Tuple[Tuple[int, ...], str]:
    """Evaluate 5, 6, or 7 cards and return the best 5-card hand score and name.
    Score is comparable: score1 > score2 means hand 1 beats hand 2.
    """
    n = len(cards)
    if n < 5:
        raise ValueError(f"Need at least 5 cards to evaluate hand, got {n}")

    if n == 5:
        score = _evaluate_5_cards(cards)
        return score, HAND_TYPE_NAMES[HandType(score[0])]

    # 6 or 7 cards: find highest scoring 5-card combination
    best_score: Optional[Tuple[int, ...]] = None
    for comb in itertools.combinations(cards, 5):
        s = _evaluate_5_cards(comb)
        if best_score is None or s > best_score:
            best_score = s

    assert best_score is not None
    return best_score, HAND_TYPE_NAMES[HandType(best_score[0])]


def compare_hands(cards1: Sequence[Card], cards2: Sequence[Card]) -> int:
    """Compare two sets of 5-7 cards.
    Returns:
       1 if cards1 wins
      -1 if cards2 wins
       0 if tie / split
    """
    s1, _ = evaluate_hand(cards1)
    s2, _ = evaluate_hand(cards2)
    if s1 > s2:
        return 1
    elif s1 < s2:
        return -1
    return 0


def calculate_equity_monte_carlo(
    hole_cards: Sequence[Card],
    board: Sequence[Card],
    opp_hole_cards: Optional[Sequence[Card]] = None,
    num_simulations: int = 300,
    rng: Optional[random.Random] = None
) -> Tuple[float, float, float]:
    """Calculate winning, tying, and losing equity using Monte Carlo rollouts.
    Returns: (win_prob, tie_prob, loss_prob).
    Total equity = win_prob + 0.5 * tie_prob.
    """
    r = rng or random.Random()
    known_ids = {c.id for c in hole_cards} | {c.id for c in board}
    if opp_hole_cards:
        known_ids |= {c.id for c in opp_hole_cards}

    remaining_deck = [Card.from_id(i) for i in range(52) if i not in known_ids]
    needed_board = 5 - len(board)

    wins = 0
    ties = 0
    losses = 0

    for _ in range(num_simulations):
        r.shuffle(remaining_deck)
        sim_deck_idx = 0

        # Opponent cards
        if opp_hole_cards is None:
            opp_c = remaining_deck[sim_deck_idx : sim_deck_idx + 2]
            sim_deck_idx += 2
        else:
            opp_c = list(opp_hole_cards)

        # Runout board
        if needed_board > 0:
            runout = board + remaining_deck[sim_deck_idx : sim_deck_idx + needed_board]
        else:
            runout = list(board)

        res = compare_hands(list(hole_cards) + runout, opp_c + runout)
        if res == 1:
            wins += 1
        elif res == 0:
            ties += 1
        else:
            losses += 1

    return wins / num_simulations, ties / num_simulations, losses / num_simulations
