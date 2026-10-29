"""GTO 6-Max Positional Opening Ranges and Hand Notation Utilities.

Implements modern equilibrium opening charts for Under The Gun (UTG),
Middle Position (MP), Cutoff (CO), Button (BTN), Small Blind (SB), and Big Blind (BB).
"""

from typing import List, Sequence, Set
from emo_poker.engine.card import Card, Rank


def cards_to_notation(c1: Card, c2: Card) -> str:
    """Convert two Card objects to canonical poker notation (e.g., 'AKs', 'AKo', '77')."""
    r1_val = c1.rank.value
    r2_val = c2.rank.value

    # Order by highest rank first
    if r1_val < r2_val:
        c1, c2 = c2, c1
        r1_val, r2_val = r2_val, r1_val

    r1_char = c1.rank.char
    r2_char = c2.rank.char

    if r1_val == r2_val:
        return f"{r1_char}{r2_char}"
    elif c1.suit == c2.suit:
        return f"{r1_char}{r2_char}s"
    else:
        return f"{r1_char}{r2_char}o"


# ==============================================================================
# GTO 6-MAX OPENING RANGES (Unopened Pots)
# ==============================================================================

# UTG: ~15.5% of hands (Tightest opening range)
UTG_RANGE: Set[str] = {
    # Pairs
    "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77",
    # Suited Broadways & Aces
    "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A5s", "A4s",
    "KQs", "KJs", "KTs", "QJs", "QTs", "JTs", "T9s", "98s",
    # Offsuit Broadways
    "AKo", "AQo", "AJo", "KQo",
}

# MP: ~19.5% of hands
MP_RANGE: Set[str] = UTG_RANGE | {
    "66", "55",
    "A7s", "A6s", "A3s", "A2s",
    "K9s", "Q9s", "J9s", "87s", "76s",
    "ATo", "KJo",
}

# CO: ~27.5% of hands
CO_RANGE: Set[str] = MP_RANGE | {
    "44", "33", "22",
    "K8s", "K7s", "K6s", "K5s",
    "Q8s", "J8s", "T8s", "97s", "86s", "75s", "65s", "54s",
    "A9o", "A8o", "KTo", "QJo", "QTo", "JTo",
}

# BTN: ~44.5% of hands (Widest opening range, maximum positional leverage)
BTN_RANGE: Set[str] = CO_RANGE | {
    # All suited Aces
    "K4s", "K3s", "K2s",
    "Q7s", "Q6s", "Q5s", "Q4s", "Q3s", "Q2s",
    "J7s", "J6s", "J5s", "T7s", "T6s", "96s", "85s", "74s", "64s", "53s", "43s",
    # Offsuit Aces & broadways/connectors
    "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
    "K9o", "K8o", "K7o",
    "Q9o", "Q8o",
    "J9o", "J8o",
    "T9o", "T8o",
    "98o", "87o", "76o",
}

# SB (Unopened to SB): ~38.0% of hands
SB_RANGE: Set[str] = {
    # Pairs
    "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55", "44", "33", "22",
    # Suited
    "AKs", "AQs", "AJs", "ATs", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
    "KQs", "KJs", "KTs", "K9s", "K8s", "K7s", "K6s", "K5s",
    "QJs", "QTs", "Q9s", "Q8s", "Q7s",
    "JTs", "J9s", "J8s", "T9s", "T8s", "98s", "87s", "76s", "65s", "54s",
    # Offsuit
    "AKo", "AQo", "AJo", "ATo", "A9o", "A8o", "A7o",
    "KQo", "KJo", "KTo", "QJo", "QTo", "JTo", "T9o",
}

# BB Defend Range vs Late Position Steal
BB_DEFEND_RANGE: Set[str] = BTN_RANGE.copy()

POSITION_RANGES = {
    "UTG": UTG_RANGE,
    "MP": MP_RANGE,
    "CO": CO_RANGE,
    "BTN": BTN_RANGE,
    "SB": SB_RANGE,
    "BB": BB_DEFEND_RANGE,
}


def get_6max_position(seat: int, dealer_seat: int, active_seats: Sequence[int]) -> str:
    """Determine 6-Max position name based on seat and button location.

    Maps clockwise from the dealer button:
      0 steps: BTN
      1 step:  SB
      2 steps: BB
      Last steps before BTN: CO, MP, UTG
    """
    if not active_seats or seat not in active_seats:
        return "BTN"

    sorted_seats = sorted(active_seats)
    n = len(sorted_seats)
    if n <= 2:
        return "BTN" if seat == dealer_seat else "BB"

    # Find clockwise distance from dealer_seat
    try:
        d_idx = sorted_seats.index(dealer_seat)
    except ValueError:
        d_idx = 0

    s_idx = sorted_seats.index(seat)
    dist = (s_idx - d_idx) % n

    if dist == 0:
        return "BTN"
    elif dist == 1:
        return "SB"
    elif dist == 2:
        return "BB"
    elif dist == n - 1:
        return "CO"
    elif dist == n - 2:
        return "MP"
    else:
        return "UTG"


def is_hand_in_position_range(cards: Sequence[Card], position: str) -> bool:
    """Check if a 2-card hand is in the GTO opening range for the given position."""
    if len(cards) != 2:
        return False
    notation = cards_to_notation(cards[0], cards[1])
    target_range = POSITION_RANGES.get(position.upper(), CO_RANGE)
    return notation in target_range
