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
    """Score an exact 5-card poker hand using fast rank/suit matching.
    Returns a comparable tuple: (HandType, tiebreakers...).
    """
    ranks = sorted([int(c.rank) for c in cards], reverse=True)
    r0, r1, r2, r3, r4 = ranks
    is_flush = (cards[0].suit == cards[1].suit == cards[2].suit == cards[3].suit == cards[4].suit)

    is_straight = False
    straight_high = 0
    if r0 - r1 == 1 and r1 - r2 == 1 and r2 - r3 == 1 and r3 - r4 == 1:
        is_straight = True
        straight_high = r0
    elif r0 == 14 and r1 == 5 and r2 == 4 and r3 == 3 and r4 == 2:
        is_straight = True
        straight_high = 5

    if is_flush and is_straight:
        return (HandType.STRAIGHT_FLUSH, straight_high)

    if r0 == r3:
        return (HandType.FOUR_OF_A_KIND, r0, r4)
    if r1 == r4:
        return (HandType.FOUR_OF_A_KIND, r1, r0)

    if r0 == r2 and r3 == r4:
        return (HandType.FULL_HOUSE, r0, r3)
    if r0 == r1 and r2 == r4:
        return (HandType.FULL_HOUSE, r2, r0)

    if is_flush:
        return (HandType.FLUSH, r0, r1, r2, r3, r4)

    if is_straight:
        return (HandType.STRAIGHT, straight_high)

    if r0 == r2:
        return (HandType.THREE_OF_A_KIND, r0, r3, r4)
    if r1 == r3:
        return (HandType.THREE_OF_A_KIND, r1, r0, r4)
    if r2 == r4:
        return (HandType.THREE_OF_A_KIND, r2, r0, r1)

    if r0 == r1 and r2 == r3:
        return (HandType.TWO_PAIR, r0, r2, r4)
    if r0 == r1 and r3 == r4:
        return (HandType.TWO_PAIR, r0, r3, r2)
    if r1 == r2 and r3 == r4:
        return (HandType.TWO_PAIR, r1, r3, r0)

    if r0 == r1:
        return (HandType.ONE_PAIR, r0, r2, r3, r4)
    if r1 == r2:
        return (HandType.ONE_PAIR, r1, r0, r3, r4)
    if r2 == r3:
        return (HandType.ONE_PAIR, r2, r0, r1, r4)
    if r3 == r4:
        return (HandType.ONE_PAIR, r3, r0, r1, r2)

    return (HandType.HIGH_CARD, r0, r1, r2, r3, r4)


def evaluate_hand_score(cards: Sequence[Card]) -> Tuple[int, ...]:
    """Fast evaluation of best 5-card score from 5, 6, or 7 cards."""
    n = len(cards)
    if n == 5:
        return _evaluate_5_cards(cards)
    if n < 5:
        raise ValueError(f"Need at least 5 cards to evaluate hand, got {n}")

    best_score: Optional[Tuple[int, ...]] = None
    for comb in itertools.combinations(cards, 5):
        s = _evaluate_5_cards(comb)
        if best_score is None or s > best_score:
            best_score = s

    assert best_score is not None
    return best_score


def evaluate_hand(cards: Sequence[Card]) -> Tuple[Tuple[int, ...], str]:
    """Evaluate 5, 6, or 7 cards and return the best 5-card hand score and name.
    Score is comparable: score1 > score2 means hand 1 beats hand 2.
    """
    score = evaluate_hand_score(cards)
    return score, HAND_TYPE_NAMES[HandType(score[0])]


def compare_hands(cards1: Sequence[Card], cards2: Sequence[Card]) -> int:
    """Compare two sets of 5-7 cards.
    Returns:
       1 if cards1 wins
      -1 if cards2 wins
       0 if tie / split
    """
    s1 = evaluate_hand_score(cards1)
    s2 = evaluate_hand_score(cards2)
    if s1 > s2:
        return 1
    elif s1 < s2:
        return -1
    return 0


def calculate_equity_monte_carlo(
    hole_cards: Sequence[Card],
    board: Sequence[Card],
    opp_hole_cards: Optional[Sequence[Card]] = None,
    num_simulations: int = 200,
    rng: Optional[random.Random] = None
) -> Tuple[float, float, float]:
    """Calculate winning, tying, and losing equity using fast Monte Carlo rollouts.
    Returns: (win_prob, tie_prob, loss_prob).
    Total equity = win_prob + 0.5 * tie_prob.
    """
    r = rng or random.Random()
    known_ids = {c.id for c in hole_cards} | {c.id for c in board}
    if opp_hole_cards:
        known_ids |= {c.id for c in opp_hole_cards}

    remaining_deck = [Card.from_id(i) for i in range(52) if i not in known_ids]
    needed_board = 5 - len(board)
    needed_cards = (2 if opp_hole_cards is None else 0) + needed_board

    wins = 0
    ties = 0
    losses = 0

    h_cards = list(hole_cards)
    b_cards = list(board)
    has_opp = opp_hole_cards is not None
    opp_fixed = list(opp_hole_cards) if has_opp else []

    for _ in range(num_simulations):
        if needed_cards > 0:
            sampled = r.sample(remaining_deck, needed_cards)
            if not has_opp:
                opp_c = sampled[:2]
                runout = b_cards + sampled[2:]
            else:
                opp_c = opp_fixed
                runout = b_cards + sampled
        else:
            opp_c = opp_fixed
            runout = b_cards

        s1 = evaluate_hand_score(h_cards + runout)
        s2 = evaluate_hand_score(opp_c + runout)
        if s1 > s2:
            wins += 1
        elif s1 == s2:
            ties += 1
        else:
            losses += 1

    return wins / num_simulations, ties / num_simulations, losses / num_simulations


def calculate_equity_multiway(
    hole_cards: Sequence[Card],
    board: Sequence[Card],
    num_opponents: int = 1,
    num_simulations: int = 150,
    rng: Optional[random.Random] = None
) -> Tuple[float, float, float]:
    """Calculate winning, tying, and losing equity against N opponents using fast Monte Carlo rollouts.
    Returns: (win_prob, tie_prob, loss_prob).
    Total equity = win_prob + (0.5 * tie_prob).
    """
    if num_opponents <= 1:
        return calculate_equity_monte_carlo(
            hole_cards=hole_cards,
            board=board,
            num_simulations=num_simulations,
            rng=rng
        )

    r = rng or random.Random()
    known_ids = {c.id for c in hole_cards} | {c.id for c in board}
    remaining_deck = [Card.from_id(i) for i in range(52) if i not in known_ids]

    needed_board = 5 - len(board)
    needed_opp_cards = 2 * num_opponents
    needed_total = needed_opp_cards + needed_board

    if needed_total > len(remaining_deck):
        num_opponents = max(1, (len(remaining_deck) - needed_board) // 2)
        needed_opp_cards = 2 * num_opponents
        needed_total = needed_opp_cards + needed_board

    wins = 0
    ties = 0
    losses = 0

    h_cards = list(hole_cards)
    b_cards = list(board)

    for _ in range(num_simulations):
        sampled = r.sample(remaining_deck, needed_total)
        runout = b_cards + sampled[needed_opp_cards:]
        hero_score = evaluate_hand_score(h_cards + runout)

        hero_beats_all = True
        hero_tied = False

        for i in range(num_opponents):
            opp_cards = sampled[2 * i: 2 * i + 2]
            opp_score = evaluate_hand_score(opp_cards + runout)
            if opp_score > hero_score:
                hero_beats_all = False
                hero_tied = False
                break
            elif opp_score == hero_score:
                hero_beats_all = False
                hero_tied = True

        if hero_beats_all:
            wins += 1
        elif hero_tied:
            ties += 1
        else:
            losses += 1

    return wins / num_simulations, ties / num_simulations, losses / num_simulations

