"""Outcome side only. The predictor and allocator do not receive future candles.

Intervals are five minutes. For a decision at t the first row is the interval
[t, t+5m). A close in row i is only known at t+(i+1)*5m. The two execution
scenarios change both costs and latency. Net returns are fractions of cash.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-14  # closed boundaries at decimal ticks, including sub-unit quotes
HOLD = 288
WINDOW = 300
BUY = 1.0015 * 1.002
SELL = 0.9985 * 0.998
INACTIVE, OUTSIDE, STOP, TRAIL, LIMIT, GAP, LOST, PROTECT, TAKE = range(9)
REASONS = (
    "inactive",
    "outside",
    "stop",
    "trailing",
    "time",
    "gap",
    "writeoff",
    "protect",
    "take",
)


def rates(lag: int) -> tuple[float, float, float, float]:
    if lag not in (1, 3):
        raise ValueError("Expected base or stress scenario")
    fee, impact = (0.002, 0.0015) if lag == 1 else (0.004, 0.003)
    return fee, impact, (1 + fee) * (1 + impact), (1 - fee) * (1 - impact)


def _validate(x, ref, minimum):
    if (
        x.ndim != 3
        or ref.ndim != 1
        or x.shape[0] < minimum
        or x.shape[1:] != (ref.size, 9)
        or not np.isfinite(ref).all()
        or (ref <= 0).any()
    ):
        raise ValueError(
            "Expected completed bars and a positive reference for each symbol"
        )


def _first(mask):
    """Offset of first True along time, or length if there is no event."""
    return np.where(mask.any(axis=0), mask.argmax(axis=0), len(mask))


def targets(x: np.ndarray, ref: np.ndarray) -> dict[str, np.ndarray]:
    """Price label independent of fills or trading exits. Keep fast moves as misses."""
    _validate(x, ref, HOLD)
    last = x[:HOLD, :, 3]
    bad = _first(~np.isfinite(last) | (last <= 0))
    up = _first(last >= ref * (1.01 - EPS))
    high = _first(last >= ref * (1.04 - EPS))
    down = _first(last <= ref * (0.975 + EPS))
    reached = (high < down) & (high < bad)
    start = up < bad
    return {
        "early": reached & (up >= 11),
        "too_soon": start & (up < 11),
        "lead": np.where(start, (up + 1) * 5, -1).astype(np.int16),
        "hit": np.where(reached, (high + 1) * 5, -1).astype(np.int16),
        "change24": np.where(bad == HOLD, last[-1] / ref - 1, np.nan),
    }


def _tradeable(b):
    return (
        np.isfinite(b[..., 0])
        & (b[..., 0] > 0)
        & (b[..., 4] > 0)
        & (b[..., 5] > 0)
        & (b[..., 6] > 0)
    )


def paths(
    x: np.ndarray,
    ref: np.ndarray,
    *,
    lag: int = 1,
    long_hold: bool = False,
    protect: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate every hypothetical entry separately, preserving rejections.

    Once an entry is reserved, lack of a traded opening is a missed attempt.
    A missing price after a purchase forces a timed liquidation attempt with
    a bounded wait. Absence of all six possible openings costs the full stake.
    """
    hold = 3 * HOLD if long_hold else HOLD
    loss, threshold, retrace = (
        (0.97, 1.06, 0.975) if long_hold else (0.975, 1.03, 0.9875)
    )
    _validate(x, ref, hold + 12)
    _, _, buy, sell = rates(lag)
    opened = x[lag, :, 0]
    active = _tradeable(x[lag])
    filled = active & (np.abs(opened / ref - 1) <= 0.005 + EPS)
    price = np.where(filled, opened, ref)
    close = x[lag : lag + hold, :, 3]
    lost = ~np.isfinite(close) | (close <= 0)
    best = np.maximum.accumulate(np.where(lost, 0.0, close), axis=0)
    stop = close <= (loss + EPS) * price
    trail = (best >= price * (threshold - EPS)) & (close <= (retrace + EPS) * best)
    # Only closed prices may arm the new exit. The next executable opening
    # can be strictly worse than cost recovery, even on a qualified trade.
    recovery = np.zeros_like(lost)
    if protect:
        recovery = (best >= price * (1.015 - EPS)) & (
            close <= price * (buy / sell + EPS)
        )
    event = np.minimum(hold - 1, _first(lost | stop | trail | recovery))
    column = np.arange(len(ref))
    which = np.select(
        [
            lost[event, column],
            stop[event, column],
            trail[event, column],
            recovery[event, column],
        ],
        [GAP, STOP, TRAIL, PROTECT],
        default=LIMIT,
    )
    due = lag + event + 1 + lag
    openings = due[None, :] + np.arange(6)[:, None]
    allowed = _tradeable(x[openings, column])
    index = _first(allowed)
    sold = index < 6
    # A failed sixth opening is known only after that interval has finished.
    when = due + index
    final = np.where(sold, x[np.minimum(when, len(x) - 1), column, 0], 0.0)
    why = np.where(
        filled, np.where(sold, which, LOST), np.where(active, OUTSIDE, INACTIVE)
    )
    return {
        "entry": np.where(filled, lag, -1).astype(np.int16),
        "exit": np.where(filled, when, -1).astype(np.int16),
        "in_price": np.where(filled, price, 0.0),
        "out_price": np.where(filled, final, 0.0),
        "net": np.where(filled, (final * sell) / (price * buy) - 1.0, 0.0),
        "why": why.astype(np.int8),
    }
