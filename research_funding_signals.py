"""Cross-market positioning hypotheses. Directional rates are inputs, never a cash flow."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from research_breadth_data import BUY, HISTORY, WEEK, C, Frame, Q, reserved
from research_breadth_model import CAPACITY, FILTERS, HORIZONS
from research_breadth_model import METHODS as SLOT_NAMES
from research_breadth_search import Orders, Portfolio, Rule
from research_funding_data import UNIT

METHODS = (
    "depth",
    "persistent",
    "unusual",
    "easing",
    "building",
    "breakout",
    "absorption",
    "recovery",
)
GATES = ("negative", "below_3bp", "below_10bp", "below_30bp", "relative_3bp")
MODES = ("normal", "spot", "matched", "opposite")


def describe(item: Portfolio) -> dict:
    # The clock and cash ledger share the breadth grid. The predictors and gates here are distinct.
    if len(METHODS) != len(SLOT_NAMES) or len(GATES) != len(FILTERS):
        raise ValueError("Incompatible clock slots")
    result = item.describe()
    for part in result["members"]:
        r = Rule.decode(part["code"])
        part["method"], part["gate"] = METHODS[r.method], GATES[r.gate]
    return result


def decode(obj: dict) -> Portfolio:
    p = Portfolio(obj["method"], tuple(q["code"] for q in obj["members"]))
    if describe(p) != obj:
        raise ValueError("Wrong predictor or gate")
    return p


@dataclass(frozen=True)
class Spot:
    valid: np.ndarray
    regimes: tuple[bool, bool]
    close: np.ndarray
    flow: np.ndarray
    change: np.ndarray
    volume: np.ndarray


def spot(p: Frame, w: int, mode: str = "all") -> Spot:
    if mode not in ("core", "all", "reserved") or not 0 <= w < p.weeks:
        raise ValueError("Invalid spot panel")
    first = HISTORY + w * WEEK
    eligible = np.array([reserved(k) for k in p.names])
    allowed = ~eligible if mode == "core" else np.ones_like(eligible)
    mask = eligible if mode == "reserved" else allowed
    past = p.x[first - WEEK - 1 : first, :, C]
    reliable = np.isfinite(past).all(axis=0) & allowed
    up = past[-1] > past[0]
    regimes = (
        bool(reliable[0] and up[0]),
        bool(2 * (up & reliable).sum() > reliable.sum()),
    )

    # All observations are from finished blocks. One sliding window per decision, including its last block.
    x = p.x[first - WEEK : first + WEEK - 1]
    end = x[WEEK - 1 :]
    previous = x[WEEK - 2 : -1, :, C]
    close = end[:, :, C]
    prices = np.lib.stride_tricks.sliding_window_view(x[:, :, C], WEEK, axis=0)
    flow = end[:, :, BUY] / end[:, :, Q]
    change = close / previous
    below_limit = change <= 1.15
    # Compare decimal quotations at the exact 15% boundary, not a rounded binary ratio.
    for i, j in np.argwhere(np.abs(change - 1.15) <= 1e-14):
        below_limit[i, j] = (
            Decimal(str(close[i, j])) * 100 <= Decimal(str(previous[i, j])) * 115
        )
    turnover = np.lib.stride_tricks.sliding_window_view(x[:, :, Q], WEEK, axis=0)
    volume = end[:, :, Q] / turnover[:, :, :-1].mean(axis=-1)
    valid = (
        mask[None]
        & np.isfinite(prices).all(axis=-1)
        & (end[:, :, Q] >= 300_000)
        & (flow >= 0.5)
        & (change >= 1.0)
        & below_limit
    )
    return Spot(valid, regimes, close, flow, change - 1, volume)


def conditions(today: np.ndarray, mean: np.ndarray) -> np.ndarray:
    # Compute strict thresholds in integer-valued units, including a previous six-day sum.
    d = np.rint(today * UNIT)
    ref = np.rint(mean * (6 * UNIT))
    return np.stack(
        (
            d < 0,
            d < -3 * (UNIT // 10000),
            d < -10 * (UNIT // 10000),
            d < -30 * (UNIT // 10000),
            (d < 0) & (6 * d < ref - 18 * (UNIT // 10000)),
        ),
        axis=1,
    )


def orders(s: Spot, observed: np.ndarray, mode: str = "normal") -> Orders:
    if observed.shape != (*s.valid.shape, 4) or mode not in MODES:
        raise ValueError("Unexpected funding view")
    today, prior, mean, mark = np.moveaxis(observed, -1, 0)
    if mode == "opposite":
        today, prior, mean = -today, -prior, -mean
    sane = np.isnan(mark) | ((mark >= 0.5 * s.close) & (mark <= 2 * s.close))
    covered = np.isfinite(observed[:, :, :3]).all(axis=-1) & sane
    valid = s.valid if mode == "spot" else s.valid & covered
    price = s.change + 0.02 * np.log(np.clip(s.volume, 0.1, 10)) + 0.04 * (s.flow - 0.5)
    result = np.zeros((WEEK, len(METHODS), len(GATES), CAPACITY), dtype=np.uint16)
    if mode in ("spot", "matched"):
        filters = np.broadcast_to(valid[:, None], (WEEK, len(GATES), len(valid[0])))
        scores = (price,) * len(METHODS)
    else:
        filters = conditions(today, mean) & valid[:, None]
        # Distinguish easing and deterioration. The last three rules ask for a spot confirmation.
        scores = (
            -today,
            -np.maximum(today, prior),
            mean - today,
            today - prior,
            prior - today,
            price,
            (s.flow - 0.5) - 2 * s.change,
            mean - today + 0.5 * (today - prior) + 0.01 * (s.flow - 0.5),
        )
    for j, score in enumerate(scores):
        if mode in ("spot", "matched") and j:
            result[:, j] = result[:, 0]
            continue
        take = np.where(filters, score[:, None], -np.inf)
        for k in range(CAPACITY):
            col = take.argmax(axis=2)
            v = np.take_along_axis(take, col[:, :, None], axis=2)[:, :, 0]
            result[:, j, :, k] = np.where(np.isfinite(v), col + 1, 0)
            np.put_along_axis(take, col[:, :, None], -np.inf, axis=2)
    return Orders(valid, s.regimes, {h: result for h in HORIZONS})
