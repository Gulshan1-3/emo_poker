"""Metrics and financial analytics for poker AI performance."""

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class PerformanceMetrics:
    total_hands: int
    net_chips: int
    win_rate_mbb_per_hand: float  # Milli-big-blinds per hand (mbb/h)
    win_rate_bb_per_100: float    # Big blinds per 100 hands (bb/100)
    max_drawdown_bb: float        # Peak-to-trough drawdown in BB
    max_drawdown_hands: int       # Longest downswing duration in hands
    volatility_bb: float          # Standard deviation of hand outcomes
    sharpe_ratio: float           # Risk-adjusted return metric
    showdowns_won_pct: float      # Showdown win rate


def compute_metrics(chip_deltas: List[int], big_blind: int = 10, showdowns_won: int = 0, total_showdowns: int = 0) -> PerformanceMetrics:
    """Compute comprehensive statistical metrics from a sequence of hand chip deltas."""
    if not chip_deltas:
        return PerformanceMetrics(
            total_hands=0, net_chips=0, win_rate_mbb_per_hand=0.0,
            win_rate_bb_per_100=0.0, max_drawdown_bb=0.0, max_drawdown_hands=0,
            volatility_bb=0.0, sharpe_ratio=0.0, showdowns_won_pct=0.0
        )

    n = len(chip_deltas)
    net_chips = sum(chip_deltas)
    deltas_bb = np.array(chip_deltas, dtype=np.float64) / big_blind

    # Win rates
    bb_per_hand = np.mean(deltas_bb)
    mbb_per_hand = bb_per_hand * 1000.0
    bb_per_100 = bb_per_hand * 100.0

    # Volatility & Sharpe
    std_bb = float(np.std(deltas_bb)) if n > 1 else 0.0
    sharpe = float((bb_per_hand / std_bb) * np.sqrt(100)) if std_bb > 1e-6 else 0.0

    # Drawdown calculation
    cumulative_bb = np.cumsum(deltas_bb)
    running_max = np.maximum.accumulate(cumulative_bb)
    drawdowns = running_max - cumulative_bb
    max_dd_bb = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Max drawdown duration
    max_dd_hands = 0
    curr_dd_hands = 0
    for dd in drawdowns:
        if dd > 0.0:
            curr_dd_hands += 1
            if curr_dd_hands > max_dd_hands:
                max_dd_hands = curr_dd_hands
        else:
            curr_dd_hands = 0

    sd_pct = (showdowns_won / total_showdowns * 100.0) if total_showdowns > 0 else 0.0

    return PerformanceMetrics(
        total_hands=n,
        net_chips=net_chips,
        win_rate_mbb_per_hand=round(float(mbb_per_hand), 2),
        win_rate_bb_per_100=round(float(bb_per_100), 2),
        max_drawdown_bb=round(float(max_dd_bb), 2),
        max_drawdown_hands=max_dd_hands,
        volatility_bb=round(std_bb, 2),
        sharpe_ratio=round(sharpe, 3),
        showdowns_won_pct=round(sd_pct, 1),
    )
