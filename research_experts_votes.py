"""Eight causal spot mandates and online weights based only on previously marked capital."""

from __future__ import annotations

import math

import numpy as np

from research_experts_data import CLOSE, HIGH, LOW, WARM, Market, Q

NAMES = ("core", "break", "wide", "relative", "steady", "recovery", "demand", "quiet")
MIXES = ("adaptive", "equal", "no_groups", "mondays", "settled")


def assign(row: np.ndarray, eligible: np.ndarray, score: np.ndarray, slots: int):
    # Input names are alphabetical, so stable sorting is the registered tie break.
    ix = np.flatnonzero(eligible & np.isfinite(score))
    chosen = ix[np.argsort(-score[ix], kind="stable")[:slots]]
    row[chosen] = 1 / slots


def advice(p: Market) -> dict[str, np.ndarray]:
    """One portfolio target per asset per day. Empty recommendations are uninvested."""
    size = len(p.names)
    btc = p.names.index("BTC")
    anchors = [btc, p.names.index("ETH")]
    trio = [*anchors, p.names.index("LTC")]
    result = {k: np.zeros((p.days, size)) for k in NAMES}
    trend = np.zeros(size, bool)
    run = np.zeros(size, bool)
    quotes = p.x[:, :, Q]
    price = p.x[:, :, CLOSE]
    hi = p.x[:, :, HIGH]
    lo = p.x[:, :, LOW]
    for d in range(p.days):
        t = d + WARM
        daily = price[t - 100 : t]
        recent = daily[-64:]
        changes = recent[1:] / recent[:-1]
        flow = quotes[t - 28 : t]
        now = recent[-1]
        valid = (
            np.isfinite(recent).all(0)
            & (flow[-1] >= 1e5)
            & (np.median(flow[-14:], axis=0) >= 2.5e5)
            & (changes.max(0) <= 3)
            & (changes.min(0) >= 0.2)
        )
        long = recent[-50:].mean(0)
        short = recent[-10:].mean(0)
        exit_ = (~valid) | (now < 0.98 * long) | (short < 0.99 * long)
        trend = (trend | ((now > 1.02 * long) & (short > long))) & ~exit_
        run = (run | (now > hi[t - 15 : t - 1].max(0))) & ~(
            exit_ | (now < lo[t - 8 : t - 1].min(0))
        )
        result["core"][d, anchors] = trend[anchors] * 0.5
        result["break"][d, trio] = run[trio] / 3
        assign(result["wide"][d], run, now / recent[-15] - 1, 3)
        returns = np.log(changes)
        move = returns[-28:].sum(0)
        past = returns[-56:]
        if np.isfinite(past[:, btc]).all():
            market = past[:, btc] - past[:, btc].mean()
            denominator = float(market @ market)
            if denominator > 1e-14:
                beta = (past * market[:, None]).sum(0) / denominator
                residual = move - beta * move[btc]
                allow = valid & (move > 0) & (residual > 0) & (now > long)
                allow[btc] = False
                assign(result["relative"][d], allow, residual, 3)
        drift = returns[-42:].sum(0)
        path = np.abs(returns[-42:]).sum(0)
        consistency = np.divide(drift, path, out=np.zeros(size), where=path > 0)
        assign(result["steady"][d], valid & (drift > 0) & (now > long), consistency, 3)
        week = now / recent[-8] - 1
        assign(
            result["recovery"][d],
            valid & (week < 0) & (move > 0) & (returns[-1] > 0) & (now > long),
            -week,
            3,
        )
        max7 = hi[t - 7 : t].max(0)
        min7 = lo[t - 7 : t].min(0)
        width = hi[t - 28 : t].max(0) - lo[t - 28 : t].min(0)
        factor = flow[-3:].mean(0) / flow[:-3].mean(0)
        compress = ((max7 - min7) < width / 2) & (now >= min7 + 0.75 * (max7 - min7))
        assign(result["demand"][d], valid & compress & (factor > 1), factor, 3)
        slow = daily.mean(0)
        sigma = returns[-28:].std(0)
        assign(
            result["quiet"][d],
            valid & (now > slow) & (daily[-20:].mean(0) > slow) & (move > 0),
            -sigma,
            4,
        )
    return result


def weights(nav: np.ndarray) -> np.ndarray:
    """Row 0 is initial cash. At row d only d prior daily results have settled."""
    if (
        nav.ndim != 2
        or len(nav) < 2
        or nav.shape[1] != len(NAMES)
        or not np.isfinite(nav).all()
        or np.any(nav < 0)
        or np.any(nav[0] <= 0)
    ):
        raise ValueError("Invalid settlement history")
    result = np.full((len(nav) - 1, len(NAMES) + 1), 1 / (len(NAMES) + 1))
    for day in range(28, len(nav) - 1):
        block = nav[max(0, day - 84) : day + 1]
        peak = np.maximum.accumulate(block, axis=0)
        fraction = np.divide(block, peak, out=np.zeros_like(block), where=peak > 0)
        dd = 1 - fraction.min(0)
        good = (block[0] > 0) & (block[-1] > 0)
        scores = np.full(len(NAMES) + 1, -0.5)
        scores[-1] = 0.0
        ix = np.flatnonzero(good)
        scores[ix] = np.log(block[-1, ix] / block[0, ix]) - 0.5 * dd[ix]
        strength = np.exp(np.clip(scores, -0.5, 0.5) * 4)
        result[day] = strength / strength.sum()
    return result


def cap(raw: np.ndarray, daily: np.ndarray, grouped: bool) -> np.ndarray:
    if (
        raw.ndim != 1
        or not np.isfinite(raw).all()
        or np.any(raw < 0)
        or raw.sum() > 1 + 1e-10
        or daily.ndim != 2
        or daily.shape[1] != len(raw)
        or len(daily) < 29
    ):
        raise ValueError("Invalid desired portfolio")
    target = np.zeros_like(raw, dtype=float)
    ix = np.flatnonzero(raw > 0)
    order = ix[np.argsort(-raw[ix], kind="stable")[:8]]
    if not grouped:
        target[order] = np.minimum(0.35, raw[order])
        return target
    data = np.diff(np.log(daily[-29:, order]), axis=0)
    centered = data - data.mean(0)
    norms = np.sqrt((centered * centered).sum(0))
    leaders = []
    remaining = []
    for j, i in enumerate(order):
        if not math.isfinite(norms[j]):
            continue
        cluster = len(leaders)
        for k, pos in enumerate(leaders):
            scale = norms[j] * norms[pos]
            if scale > 1.0e-14 and centered[:, j] @ centered[:, pos] >= 0.8 * scale:
                cluster = k
                break
        if cluster == len(leaders):
            leaders.append(j)
            remaining.append(0.5)
        part = min(float(raw[i]), 0.35, max(0.0, remaining[cluster]))
        target[i] = part
        remaining[cluster] -= part
    return target


def combine(
    m: Market, views: dict[str, np.ndarray], nav: np.ndarray, mode: str
) -> np.ndarray:
    shape = (m.days, len(m.names))
    if (
        mode not in MIXES
        or set(views) != set(NAMES)
        or any(t.shape != shape for t in views.values())
        or nav.shape != (m.days + 1, len(NAMES))
    ):
        raise ValueError("Mismatched portfolios")
    if mode == "equal":
        raw = np.zeros(shape)
        for name in NAMES:
            raw += views[name]
        raw /= len(NAMES)
    else:
        blend = weights(nav)
        raw = 0.4 * views["core"]
        for i, k in enumerate(NAMES):
            raw += 0.6 * views[k] * blend[:, i, None]
    return np.array(
        [
            cap(row, m.x[WARM + d - 29 : WARM + d, :, CLOSE], mode != "no_groups")
            for d, row in enumerate(raw)
        ]
    )
