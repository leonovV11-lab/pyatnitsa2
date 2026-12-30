"""Synchronous spot features from closed bars, before any execution or labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_launch_okx_model import HOUR

STEP = HOUR // 2
LOOKBACK = 49 * HOUR
LIFE = 12 * HOUR
TIME_EXIT = 11 * HOUR
FACTORS = (
    "relative_half_hour",
    "relative_6h",
    "relative_24h",
    "vol_24h",
    "turnover_surge",
    "compression",
    "location",
    "breadth",
    "btc_6h",
    "btc_24h",
    "capacity",
    "trend_times_turnover",
    "recent_break",
)


@dataclass(frozen=True)
class View:
    tick: int
    names: tuple[str, ...]
    seen: int
    ids: np.ndarray
    price: np.ndarray
    hour: np.ndarray
    limit: np.ndarray
    trail: np.ndarray
    beta: np.ndarray
    breadth: float
    x: np.ndarray


def view(t: int, names: tuple[str, ...], past: np.ndarray):
    """Each row below uses the same information cutoff for all symbols."""
    if (
        t % STEP
        or names != tuple(sorted(set(names)))
        or "BTC" not in names
        or past.shape != (LOOKBACK, len(names), 7)
    ):
        raise ValueError("wrong half-hour history or universe")
    b = names.index("BTC")
    active = past[-HOUR:, :, 6] > 0
    complete = np.asarray(
        (
            np.isfinite(past[:, :, 3])
            & (past[:, :, 3] > 0)
            & np.isfinite(past[:, :, 5])
        ).all(axis=0)
    )
    seen = int(np.isfinite(past[-1, :, 3]).sum())
    hour = past[-HOUR:, :, 5].sum(0)
    paid = past[-288:, :, 5].reshape(48, STEP, len(names)).sum(1)
    day = paid.sum(0)
    # 48 half-hours, linear interpolation at order statistic 11.75.
    order = np.partition(paid, [11, 12], axis=0)
    cap = np.minimum(0.001 * hour, 0.005 * (0.25 * order[11] + 0.75 * order[12]))
    good = (
        complete
        & active[-1]
        & (active.sum(0) >= 10)
        & (hour >= 20000.0 - 1e-8)
        & (day >= 500000.0 - 1e-7)
        & (cap >= 10.0)
        & complete[b]
    )
    ids = np.flatnonzero(good)
    if not ids.size:
        empty = np.empty(0)
        return View(
            t,
            names,
            seen,
            ids,
            empty,
            empty,
            empty,
            empty,
            empty,
            0.0,
            np.empty((0, len(FACTORS))),
        )
    px = past[-1, ids, 3].copy()
    log = np.log(past[-1::-HOUR, :, 3][::-1])
    market = log[:, b]
    price = log[:, ids]
    # Estimation of beta excludes the last six hours.
    returns = np.diff(price, axis=0)
    bench = np.diff(market[:-6])
    centered = bench - bench.mean()
    ss = centered @ centered
    beta = (
        np.clip((centered @ (returns[:-6] - returns[:-6].mean(0))) / ss, -3.0, 3.0)
        if ss > 1e-16
        else np.zeros(len(ids))
    )
    sigma = returns[-24:].std(0)
    distance = np.clip(2.5 * sigma, 0.015, 0.08)
    scale = np.maximum(sigma, 0.002)
    btc6 = market[-1] - market[-7]
    btc24 = market[-1] - market[-25]
    last6 = price[-1] - price[-7]
    half = price[-1] - np.log(past[-1 - STEP, ids, 3])
    btc_half = market[-1] - np.log(past[-1 - STEP, b, 3])
    zhalf = (half - beta * btc_half) / (scale * np.sqrt(0.5))
    z6 = (last6 - beta * btc6) / (scale * np.sqrt(6.0))
    z24 = (price[-1] - price[-25] - beta * btc24) / (scale * np.sqrt(24.0))
    breadth = float(np.mean(last6 > 0))
    # Ignore zero-volume quotes when forming the prior high and low.
    p = past[-6 * HOUR : -STEP, ids]
    mask = p[:, :, 6] > 0
    high = np.where(mask, p[:, :, 1], -np.inf).max(0)
    low = np.where(mask, p[:, :, 2], np.inf).min(0)
    spread = high - low
    position = np.divide(
        2 * px - high - low, spread, out=np.zeros_like(px), where=spread > 0
    )
    surge = np.log((paid[-1, ids] + 1.0) / (paid[:-1, ids].mean(0) + 1.0))
    compressed = -np.log(np.maximum(spread / px, 0.001) / (scale * np.sqrt(6.0)))
    x = np.column_stack(
        [
            zhalf,
            z6,
            z24,
            np.log(scale / 0.01),
            surge,
            compressed,
            position,
            np.full(len(px), 4 * (breadth - 0.5)),
            np.full(len(px), btc6 / 0.02),
            np.full(len(px), btc24 / 0.03),
            np.log(cap[ids] / 100.0),
            np.clip(z6, -2.0, 2.0) * np.clip(surge, -2.0, 2.0),
            np.maximum(position - 0.8, 0.0) * np.maximum(compressed, 0.0),
        ]
    )
    if not np.isfinite(x).all() or not np.isfinite(distance).all():
        raise ValueError("invalid features")
    return View(
        t,
        names,
        seen,
        ids,
        px,
        hour[ids],
        cap[ids],
        distance,
        beta,
        breadth,
        np.clip(x, -3.0, 3.0),
    )
