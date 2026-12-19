"""Price and turnover features at six-hour decision points, without intrabar ordering assumptions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from research_barrier_data import HISTORY, TICK, WEEK, C, H, L, Q, Series, V
from research_relay_features import span_sum

FAMILIES = (
    "reclaim",
    "breakout",
    "catch_up",
    "volume_pressure",
    "efficient_move",
    "vwap_reversal",
    "orderly_pullback",
    "demand_acceleration",
)
HOURS = (1, 3, 6, 12)
CONFIRM = ("last_hour", "money_flow", "relative_quiet", "one_day")
WEIGHTS = (0.35, 0.8, 1.5)
GATES = ("all", "btc", "breadth", "rebound", "rush")
SCORES = len(FAMILIES) * len(HOURS) * len(CONFIRM) * len(WEIGHTS)
ENTRIES = SCORES * len(GATES)


@dataclass(frozen=True)
class Candidates:
    buys: np.ndarray
    regimes: np.ndarray


def decode_entry(code: int) -> dict:
    if not 0 <= code < ENTRIES:
        raise ValueError("Invalid signal")
    score, gate = divmod(code, len(GATES))
    z, w = divmod(score, len(WEIGHTS))
    branch, confirm = divmod(z, len(CONFIRM))
    main, window = divmod(branch, len(HOURS))
    return {
        "mechanism": FAMILIES[main],
        "hours": HOURS[window],
        "confirm": CONFIRM[confirm],
        "weight": WEIGHTS[w],
        "gate": GATES[gate],
    }


def _average(block: np.ndarray) -> np.ndarray:
    count = np.isfinite(block).sum(axis=1)
    return np.where(count >= 3, np.nansum(block, axis=1) / np.maximum(1, count), np.nan)


def _rank(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Winsorized cross-sectional signal, missing names cannot win."""
    x = np.where(valid, x, np.nan)
    residual = x - _average(x)[:, None]
    scale = np.sqrt(_average(residual**2))
    return np.clip(residual / np.maximum(scale[:, None], 1e-10), -3, 3)


def _window(x: np.ndarray, edge: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    view = np.lib.stride_tricks.sliding_window_view(x, period, axis=0)[edge - period]
    return np.min(view, axis=2), np.max(view, axis=2)


def choices(p: Series) -> Candidates:
    high, low, c, v, q = (p.x[:, :, k] for k in (H, L, C, V, Q))
    edge = np.arange(HISTORY, len(c), TICK)
    now = c[edge - 1]
    diff = np.diff(np.log(c), axis=0, prepend=np.nan)
    clv = (2 * c - low - high) / np.maximum(high - low, 1e-10)
    norm = np.sqrt(np.maximum(1e-9, span_sum(diff**2, edge, 672) / 672))
    basevol = span_sum(q, edge, 672) / 672
    d1 = np.log(now / c[edge - 97])
    h1 = np.log(now / c[edge - 5])
    bounce = np.log(now / c[edge - 25])
    # Use the same short sum as in the cash ledger, including the exact floor.
    q4 = np.array([[math.fsum(q[t - 16 : t, a]) for a in range(q.shape[1])] for t in edge])
    eligible = (q4 >= 1e6) & (q[edge - 1] > 0) & np.isfinite(now) & np.isfinite(norm) & np.isfinite(basevol)
    money = span_sum(clv * q, edge, 16) / q4
    quiet = -np.sqrt(np.maximum(0.0, span_sum(diff**2, edge, 24) / 24)) / norm
    controls = np.array([_rank(a, eligible) for a in (h1 / norm, money, quiet, d1 / norm)])
    breadth = _average(np.sign(d1))
    turnover = _average(q4 / (16 * basevol))
    gates = np.array(
        [
            np.ones(len(edge), bool),
            now[:, 0] > c[edge - 673, 0],
            breadth > 0,
            (breadth < -0.1) & (_average(bounce) > 0),
            turnover > 1.0,
        ]
    )
    ranking = np.zeros((SCORES, len(edge)), np.uint8)
    for wi, h in enumerate(HOURS):
        n = h * 4
        scale = norm * np.sqrt(n)
        d = np.log(now / c[edge - n - 1]) / scale
        earlier = np.log(c[edge - n - 1] / c[edge - 2 * n - 1]) / scale
        flow = span_sum(q, edge, n)
        surprise = np.log(flow / (basevol * n))
        ratio = span_sum(clv * q, edge, n) / flow
        pre_ratio = span_sum(clv * q, edge - n, n) / span_sum(q, edge - n, n)
        reference = flow / span_sum(v, edge, n)
        vwap = np.log(now / reference) / scale
        low_now, _ = _window(low, edge, n)
        low_before, _ = _window(low, edge - n, 96)
        _, prior_high = _window(high, edge - n, 96)
        compression = np.sqrt(np.maximum(0.0, span_sum(diff**2, edge - n, n) / n)) / norm
        efficiency = np.log(now / c[edge - n - 1]) / np.maximum(span_sum(np.abs(diff), edge, n), 1e-10)
        sweep = np.maximum(0.0, np.log(low_before / low_now) / scale)
        reclaim = np.log(now / low_now) / scale
        levels = (
            np.minimum(sweep, reclaim) + 0.25 * surprise + ratio,
            np.log(now / prior_high) / scale / (0.3 + compression) + 0.3 * surprise,
            -earlier + d * 0.4 + np.maximum(0.0, h1 / norm) * 0.2,
            ratio + 0.45 * (ratio - pre_ratio) + 0.15 * surprise,
            efficiency * (1 + np.clip(surprise, -0.9, 2.0)),
            -vwap + 0.2 * ratio + 0.15 * surprise,
            d1 / (norm * np.sqrt(96)) - np.abs(d + 0.5) - 0.3 * surprise,
            (ratio - pre_ratio) + 0.3 * (d - earlier) + 0.2 * surprise,
        )
        for fi, x in enumerate(levels):
            main = _rank(x, eligible)
            for ci, confirmation in enumerate(controls):
                for weight, w in enumerate(WEIGHTS):
                    board = main + w * confirmation
                    board[~np.isfinite(board)] = -np.inf
                    index = ((fi * len(HOURS) + wi) * len(CONFIRM) + ci) * len(WEIGHTS) + weight
                    ranking[index] = np.where(board.max(axis=1) > 0, board.argmax(axis=1) + 1, 0)
    buys = np.where(gates[None], ranking[:, None], 0)
    return Candidates(buys.reshape(ENTRIES, p.weeks, WEEK // TICK), gates[:, :: WEEK // TICK])
