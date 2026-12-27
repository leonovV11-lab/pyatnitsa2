"""As-of BTC and ETH futures positioning. No orders, no imputation of missing releases."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from research_launch_context import asof
from research_launch_interest import load, load_extra
from research_launch_panel import STEP, start

COINS = ("BTCUSDT", "ETHUSDT")
NAMES = (
    "oi_log4h",
    "oi_log24h",
    "top_accounts",
    "top_positions",
    "accounts",
    "aggressive_hour",
)
LAG = 1800
STALE = 900


def clock(w: int):
    if not -5 <= w <= 103:
        raise ValueError("outside meta-forecast history")
    return (
        int(start(w).timestamp())
        + np.arange(36 if w == 103 else 42, dtype=np.int64) * STEP * 300
    )


def positioning(times, series):
    """Receive time is a conservative assumption, not a reconstructed feed."""
    if (
        times.ndim != 1
        or times.dtype.kind != "i"
        or np.any(np.diff(times) <= 0)
        or series.ndim != 2
        or series.shape[1] != 7
        or not np.isfinite(series[:, 0]).all()
        or np.any(series[:, 0] % 300)
        or np.any(np.diff(series[:, 0]) <= 0)
        or np.isinf(series).any()
        or np.any(series[:, 1:] < 0)
    ):
        raise ValueError("bad positioning times or values")
    t = times - LAG
    source = series[:, 0].astype(np.int64)
    # OI in contracts, not notional value (the latter also changes with price).
    raw = series[:, 1]
    log_oi = np.log(np.where(raw > 0, raw, np.nan))
    current = asof(t, source, log_oi, STALE)
    result = [current - asof(t - h * 3600, source, log_oi, STALE) for h in (4, 24)]
    r = series[:, 3:]
    share = r / (1.0 + r)
    result.extend(asof(t, source, s, STALE) for s in share[:, :3].T)
    # Never forward-fill the same observation into several 5-minute slots.
    flow = 2 * share[:, 3] - 1
    tick = np.arange(12, dtype=np.int64) * 300
    last = np.column_stack([asof(t - offset, source, flow, 0) for offset in tick])
    n = np.isfinite(last).sum(1)
    mean = np.nansum(last, axis=1) / np.maximum(n, 1)
    result.append(np.where(n >= 10, mean, np.nan))
    return np.column_stack(result)


def panel(root: Path, tail: bool):
    times = {w: clock(w) for w in range(-5, 104 if tail else 103)}
    all_times = np.concatenate(list(times.values()))
    blocks = []
    for name in COINS:
        series = load(root / "interest10", name)
        if tail:
            extra = load_extra(root / "interest10_tail", name)
            series = np.vstack((series, extra))
        blocks.append(positioning(all_times, series))
    matrix = np.column_stack(blocks)
    names = [s + "." + k for s in COINS for k in NAMES]
    stats = {
        name: [int(np.isfinite(col).sum()), len(col)]
        for name, col in zip(names, matrix.T, strict=True)
    }
    return {w: matrix[np.searchsorted(all_times, t)] for w, t in times.items()}, stats
