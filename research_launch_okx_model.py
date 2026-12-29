"""Causal cross-sectional analogues on OKX SPOT.

Price and turnover are the only inputs. A market hour, not an individual
coin, is the sampling unit. Each prediction records the historical neighbours
that made it. Shared regimes still induce serial and cross-asset dependence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from research_launch_okx_fills import HORIZON

HOUR = 12
LENGTH = 175
PAST = 84
N_ANALOG = 42
FACTORS = (
    "relative_6h",
    "relative_prev_day",
    "vol_day",
    "turnover_shift",
    "location",
    "btc_day",
    "breadth",
)


@dataclass(frozen=True)
class View:
    tick: int
    names: tuple[str, ...]
    ids: np.ndarray
    price: np.ndarray
    hour: np.ndarray
    day: np.ndarray
    beta: np.ndarray
    x: np.ndarray
    breadth: float


def features(tick: int, names: tuple[str, ...], past: np.ndarray) -> View:
    if (
        tick % HOUR
        or names != tuple(sorted(set(names)))
        or "BTC" not in names
        or past.shape != (LENGTH, HOUR, len(names), 7)
    ):
        raise ValueError("past 175 hours required in canonical order")
    price = past[:, -1, :, 3]
    # A flat interval without a trade carries the last price in OKX history.
    # Its candle cannot extend the high/low of an active interval.
    active = past[-6:, :, :, 6] > 0
    high = np.where(active, past[-6:, :, :, 1], -np.inf).max((0, 1))
    low = np.where(active, past[-6:, :, :, 2], np.inf).min((0, 1))
    money = past[-24:, :, :, 5].sum(axis=1)
    current = money[-1]
    daily = money.sum(0)
    ok = past[-1, :, :, 6] > 0
    good = (np.isfinite(price) & (price > 0)).all(0)
    good &= np.isfinite(daily) & np.isfinite(high) & np.isfinite(low)
    good &= (
        ok[-1]
        & (ok.sum(0) >= 10)
        & (current >= 20000 - 1e-9)
        & (daily >= 500000 - 1e-8)
    )
    b = names.index("BTC")
    if not (np.isfinite(price[:, b]) & (price[:, b] > 0)).all():
        good[:] = False
    ids = np.flatnonzero(good)
    last = price[-1].copy()
    if not len(ids):
        return View(
            tick,
            names,
            ids,
            last,
            current,
            daily,
            np.empty(0),
            np.empty((0, len(FACTORS))),
            0.0,
        )

    # Compute beta on [t - 174h, t - 6h]. All 168 increments are known.
    log = np.log(price[:, ids])
    btc = np.log(price[:, b])
    market = np.diff(btc[:-6])
    asset = np.diff(log[:-6], axis=0)
    m = market - market.mean()
    y = asset - asset.mean(0)
    ss = float(m @ m)
    beta = np.clip((m @ y) / ss, -3.0, 3.0) if ss > 1e-16 else np.zeros(len(ids))
    std = asset.std(0)
    scale = np.maximum(std, 0.002)
    move = (log[-1] - log[-7]) - beta * (btc[-1] - btc[-7])
    prior = (log[-7] - log[-31]) - beta * (btc[-7] - btc[-31])
    gain = log[-1] - log[-25]
    breadth = float(np.mean(gain > 0.0))
    ratio = (money[-6:, ids].sum(0) + 1.0) / (money[:-6, ids].sum(0) / 3.0 + 1.0)
    width = high[ids] - low[ids]
    pos = np.divide(
        last[ids] - low[ids], width, out=np.full(len(ids), 0.5), where=width > 0
    )
    x = np.column_stack(
        [
            move / (scale * np.sqrt(6)),
            prior / (scale * np.sqrt(24)),
            np.log(np.maximum(std * np.sqrt(24), 0.002) / 0.03),
            np.log(ratio),
            2 * pos - 1,
            np.full(len(ids), (btc[-1] - btc[-25]) / 0.02),
            np.full(len(ids), 4 * (breadth - 0.5)),
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("non-finite predictor")
    return View(
        tick, names, ids, last, current, daily, beta, np.clip(x, -3.0, 3.0), breadth
    )


@dataclass(frozen=True)
class Observation:
    view: View
    change: np.ndarray
    net: np.ndarray
    filled: np.ndarray


@dataclass(frozen=True)
class Estimates:
    times: np.ndarray
    symbols: np.ndarray
    distance: np.ndarray
    up: np.ndarray
    low: np.ndarray
    median: np.ndarray
    high: np.ndarray
    expected: np.ndarray
    p_win: np.ndarray
    p_fill: np.ndarray
    score: np.ndarray
    old: np.ndarray
    recent: np.ndarray
    order: np.ndarray
    forced: np.ndarray
    count: np.ndarray


def _distance(q, prior):
    x, y = q.x, prior.x
    # Direct differences avoid tiny negative distances and unstable ties.
    dist = np.zeros((len(x), len(y)))
    for k in range(x.shape[1]):
        dist += (x[:, k, None] - y[None, :, k]) ** 2
    choice = dist.argmin(1)
    return choice, dist[np.arange(len(x)), choice]


def forecast(q: View, history: list[Observation]):
    if len(history) != PAST or any(
        obs.view.tick != q.tick - (PAST - k) * HORIZON or obs.view.names != q.names
        for k, obs in enumerate(history)
    ):
        raise ValueError("history must fully precede forecast at six-hour spacing")
    n = len(q.ids)
    rows = np.arange(n)[:, None]
    times = np.full((n, N_ANALOG), -1, dtype=np.int64)
    symbols = np.full((n, N_ANALOG), -1, dtype=np.int32)
    distance = np.full((n, N_ANALOG), np.nan)
    up, lo, mid, hi, expected, win, fill, score, old, recent = (
        np.full(n, np.nan) for _ in range(10)
    )
    count = np.zeros(n, dtype=np.int16)
    past = [z for z in history if len(z.view.ids)]
    if len(past) < N_ANALOG or not n:
        return Estimates(
            times,
            symbols,
            distance,
            up,
            lo,
            mid,
            hi,
            expected,
            win,
            fill,
            score,
            old,
            recent,
            q.ids[:0],
            q.ids[:0],
            count,
        )
    cand = np.empty((n, len(past)), dtype=np.int32)
    dist = np.empty_like(cand, dtype=float)
    observed, net, executed = (np.empty_like(dist) for _ in range(3))
    for j, z in enumerate(past):
        v = z.view
        if (
            any(a.shape != v.ids.shape for a in (z.change, z.net, z.filled))
            or not np.isfinite(z.net).all()
        ):
            raise ValueError("incomplete historical outcome")
        idx, dist[:, j] = _distance(q, v)
        cand[:, j] = v.ids[idx]
        observed[:, j] = z.change[idx]
        net[:, j] = z.net[idx]
        executed[:, j] = z.filled[idx]
    # Resolve distance ties in favour of the most recent completed window.
    idx = len(past) - 1 - np.argsort(dist[:, ::-1], axis=1, kind="stable")[:, :N_ANALOG]
    idx.sort(1)
    times[:] = np.array([z.view.tick for z in past])[idx]
    symbols[:] = cand[rows, idx]
    distance[:] = np.sqrt(dist[rows, idx])
    ret = observed[rows, idx]
    known = np.isfinite(ret)
    count[:] = known.sum(1)
    valid = count > 0
    if valid.any():
        up[valid] = (ret[valid] > 0).sum(1) / count[valid]
        lo[valid], mid[valid], hi[valid] = np.nanquantile(
            ret[valid], [0.1, 0.5, 0.9], axis=1
        )
    money = net[rows, idx]
    completed = executed[rows, idx] > 0
    fill[:] = completed.mean(1)
    nc = completed.sum(1)
    win[:] = np.divide(((money > 0) & completed).sum(1), nc, out=win, where=nc > 0)
    expected[:] = money.mean(1)
    clipped = np.clip(money, -0.05, 0.05)
    score[:] = clipped.mean(1)
    old[:] = clipped[:, : N_ANALOG // 2].mean(1)
    recent[:] = clipped[:, N_ANALOG // 2 :].mean(1)
    rank = np.argsort(-score, kind="stable")
    stable = (old > 0) & (recent > 0) & valid
    return Estimates(
        times,
        symbols,
        distance,
        up,
        lo,
        mid,
        hi,
        expected,
        win,
        fill,
        score,
        old,
        recent,
        q.ids[rank[stable[rank]][:9]],
        q.ids[rank[valid[rank]][:9]],
        count,
    )


class Memory:
    def __init__(self):
        self.groups: dict[int, deque[Observation]] = {}

    def add(self, z: Observation, now: int):
        if now != z.view.tick + HORIZON or now % HOUR:
            raise ValueError("outcome not mature")
        group = self.groups.setdefault(now % HORIZON, deque(maxlen=PAST))
        if group and group[-1].view.tick + HORIZON != z.view.tick:
            raise ValueError("duplicate or skipped historical sample")
        group.append(z)

    def predict(self, q: View):
        return forecast(q, list(self.groups.get(q.tick % HORIZON, ())))
