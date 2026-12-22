"""Market votes and liquid cross-sectional sleeves. Nothing trades at the decision price."""

from __future__ import annotations

import numpy as np

from research_experts_data import DAY, HIGH, LOW, MARK, WARM, Market, Q
from research_pairwise_book import CASES, Week, replay
from research_pairwise_model import ranks
from research_vote_grid import COLUMNS, DAYS, FACTORS

MINIMUM = 8


def factors(x: np.ndarray, ids: np.ndarray, btc: int, eth: int, d: int) -> tuple:
    """Compare two disjoint d-day samples of closing prices. Each has d-1 changes."""
    px = np.log(x[-2 * d :, :, MARK])
    v = x[-2 * d :, :, Q]
    before = px[:d]
    now = px[d:]
    ch = now[-1] - now[0]
    past = before[-1] - before[0]
    r = np.diff(now[:, ids], axis=0)
    old = np.diff(before[:, ids], axis=0)
    a = ch[ids]
    b = past[ids]
    recent = np.nanmean(v[d:, ids], axis=0)
    earlier = np.nanmean(v[:d, ids], axis=0)
    order = np.argsort(earlier, kind="stable")
    k = len(ids) // 2
    high = np.log(np.nanmax(x[-d:, ids, HIGH], axis=0))
    low = np.log(np.nanmin(x[-d:, ids, LOW], axis=0))
    h = float(np.log(np.nanmax(x[-d:, btc, HIGH])))
    l = float(np.log(np.nanmin(x[-d:, btc, LOW])))
    return (
        ch[btc] > 0,
        ch[eth] > 0,
        ch[eth] > ch[btc],
        np.mean(a > 0) > 0.5,
        np.mean(a > ch[btc]) > 0.5,
        np.mean(a[order[-k:]]) > np.mean(a[order[:k]]),
        now[-1, btc] > now[:, btc].mean(),
        np.mean(r > 0) > 0.5,
        np.diff(now[:, btc]).std() < np.diff(before[:, btc]).std(),
        a.std() < b.std(),
        recent.sum() > earlier.sum(),
        np.nanmean(v[d:, btc]) * earlier.sum() > np.nanmean(v[:d, btc]) * recent.sum(),
        now[-1, btc] > (h + l) * 0.5,
        np.mean(now[-1, ids] > (high + low) * 0.5) > 0.5,
        np.mean(recent > earlier) > 0.5,
        np.dot(ranks(a), ranks(b)) > 0,
        np.median(r.std(0)) < np.median(old.std(0)),
    )


def baskets(x: np.ndarray, ids: np.ndarray, btc: int) -> np.ndarray:
    prices = np.log(x[:, ids, MARK])
    move = np.diff(prices, axis=0)[-56:]
    benchmark = np.diff(np.log(x[:, btc, MARK]))[-56:]
    volume = x[:, ids, Q]
    residual = move - benchmark[:, None]
    quiet = ranks(move[-28:-7].std(0) - move[-7:].std(0))
    flow = ranks(np.log(volume[-7:].mean(0) / np.nanmean(volume[-28:-7], axis=0)))
    edge = ranks(residual[-14:].sum(0))
    early = quiet + flow + edge
    stability = -ranks(move[-28:].std(0))
    trend = ranks(move[:-7].sum(0))
    pullback = trend - ranks(move[-7:].sum(0)) + stability
    down = ranks(residual[benchmark < 0].sum(0))
    up = ranks(residual[benchmark > 0].sum(0))
    resilience = down + up + stability
    z = np.zeros((3, x.shape[1]))
    for k, score in enumerate((early, pullback, resilience)):
        top = np.argsort(-np.round(score, 12), kind="stable")[:4]
        z[k, ids[top]] = 0.25
    return z


def setup(p: Market, w: int) -> tuple[bool, np.ndarray, np.ndarray]:
    if not 0 <= w < p.days // 7:
        raise ValueError("Invalid week")
    x = p.x[w * 7 : w * 7 + WARM]
    full = np.asarray(np.isfinite(x[:, :, MARK]).all(0))
    q = x[:, :, Q]
    # No interpolation of closing prices or of yesterday's capacity.
    full &= np.isfinite(q[-7:]).all(0) & (np.isfinite(q).sum(0) >= WARM - 2)
    ids = np.flatnonzero(full & (q[-1] >= 500000))
    if len(ids):
        ids = ids[np.nanmedian(q[-28:, ids], axis=0) >= 2000000]
    btc = p.names.index("BTC")
    eth = p.names.index("ETH")
    if len(ids) < MINIMUM or not full[btc] or not full[eth]:
        return False, np.zeros(COLUMNS, bool), np.zeros((3, len(full)))
    flags = np.array([factors(x, ids, btc, eth, d) for d in DAYS], dtype=bool)
    if flags.shape != (len(DAYS), len(FACTORS)):
        raise ArithmeticError("Incomplete votes")
    bits = np.empty(COLUMNS, bool)
    bits[::2] = flags.T.ravel()
    bits[1::2] = ~bits[::2]
    return True, bits, baskets(x, ids, btc)


def panel(p: Market) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, b, t = zip(*(setup(p, w) for w in range(p.days // 7)), strict=True)
    return np.array(r), np.stack(b), np.stack(t, axis=1)


def unit_results(
    p: Market, data: list[Week], target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The training proxy resets capital. Validation and final execution do not."""
    if target.shape != (3, p.days // 7, len(p.names)) or len(data) != p.days // 7:
        raise ValueError("Different weeks or instruments")
    raw = np.empty((2, 3, len(data)))
    hit = np.zeros_like(raw, dtype=bool)
    for w, (q, marks) in enumerate(data):
        if q.first != p.first + w * 7 * DAY or not np.shares_memory(q.x, p.x):
            raise ValueError("Changed inputs for label")
        for c, key in enumerate(CASES):
            for i, series in enumerate(target):
                result = replay(q, [(q, marks)], series[w : w + 1], key)["weeks"][0]
                raw[c, i, w] = result["ratio"]
                hit[c, i, w] = result["hit"]
    return raw, hit


def route(target: np.ndarray, path: np.ndarray) -> np.ndarray:
    if (
        path.ndim != 1
        or path.dtype.kind != "i"
        or target.ndim != 3
        or target.shape[:2] != (3, len(path))
        or np.any(path < -1)
        or np.any(path >= 3)
    ):
        raise ValueError("Bad route")
    z = target[path, np.arange(len(path))]
    z[path < 0] = 0
    return z


def extend(p: Market, names: tuple[str, ...], start: int, extra: np.ndarray) -> Market:
    if (
        names != p.names
        or start != p.first + (p.days - 7) * DAY
        or extra.shape != (14, len(names), 9)
        or extra.dtype != np.float64
        or not np.array_equal(extra[:7], p.x[-7:], equal_nan=True)
    ):
        raise ValueError("Extension must share one identical week")
    return type(p)(p.venue, p.first, names, np.concatenate((p.x, extra[7:])))
