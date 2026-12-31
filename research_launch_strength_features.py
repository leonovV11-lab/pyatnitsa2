"""One causally available cross-section of OKX spot at a six-hour boundary."""

from __future__ import annotations

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_universe_features import DAY, HOUR

STEP = 6 * HOUR
BLOCKS = DAY // STEP
HISTORY = 14 * BLOCKS
CHOICES = ("persistent", "raw", "ungated", "liquid", "btc")
TABLE = (
    "symbol",
    "volume_rank",
    "price",
    "hour",
    "median",
    "week",
    "absolute",
    "relative",
    "rank",
)


def packet(x: np.ndarray):
    """Compress only the completed six hours. Missing quotes invalidate a whole lookback."""
    require(x.ndim == 3 and x.shape[0] == STEP and x.shape[2] == 6, "bad time block")
    tail = x[-HOUR:]
    return np.stack(
        (
            x[-1, :, 3],
            x[:, :, 5].sum(axis=0),
            (x[:, :, 4] > 0).sum(axis=0),
            tail[:, :, 5].sum(axis=0),
            (tail[-3:, :, 4] > 0).all(axis=0),
            (tail[:, :, 4] > 0).any(axis=0),
        ),
        axis=1,
    )


def ranking(closes: np.ndarray):
    require(
        closes.ndim == 2
        and len(closes) == 8
        and closes.shape[1] > 0
        and np.isfinite(closes).all()
        and np.all(closes > 0),
        "expected 8 live boundaries",
    )
    daily = np.log(closes[1:] / closes[:-1])
    excess = daily - np.median(daily, axis=1, keepdims=True)

    def omit_high(a):
        return np.round(np.sort(a, axis=0)[:-1].sum(axis=0), 12)

    return np.round(daily.sum(axis=0), 12), omit_high(daily), omit_high(excess)


def screen(names: tuple[str, ...], h: np.ndarray):
    """Names are ordered independently of prices. No membership before observation."""
    n = len(names)
    require(
        n and names == tuple(sorted(set(names))) and h.shape == (HISTORY, n, 6),
        "wrong cross-section",
    )
    daily = h.reshape(14, BLOCKS, n, 6)
    close = daily[-8:, -1, :, 0]
    fresh = (daily[-8:, -1, :, 5] > 0).all(axis=0)
    full = np.isfinite(h).all(axis=(0, 2))
    median = np.median(daily[:, :, :, 1].sum(axis=1), axis=0)
    count = daily[:, :, :, 2].sum(axis=1).min(axis=0)
    hour = h[-1, :, 3]
    live = h[-1, :, 4] > 0
    liquid = (
        full & fresh & live & (hour >= 100000) & (median >= 1000000) & (count >= 24)
    )
    # np.flatnonzero returns increasing, hence alphabetical, indices.
    ids = np.flatnonzero(liquid)
    cohort = ids[np.argsort(-median[ids], kind="stable")[:30]]
    positions = np.zeros(n, dtype=np.int8)
    positions[cohort] = np.arange(1, len(cohort) + 1)
    info = {
        "full": full,
        "liquid": liquid,
        "position": positions,
        "fresh": fresh,
        "live": live,
        "hour": hour,
        "price": close[-1],
        "median": median,
        "min_active": count,
    }
    plan: dict[str, list[int]] = {k: [] for k in CHOICES}
    rows = []
    if not len(cohort):
        return info, plan, rows
    total, absolute, relative = ranking(close[:, cohort])
    pool = sorted(
        (j for j in range(len(cohort)) if absolute[j] > 0 and relative[j] > 0),
        key=lambda j: (-relative[j], names[cohort[j]]),
    )
    raw = sorted(
        (j for j in range(len(cohort)) if total[j] > 0),
        key=lambda j: (-total[j], names[cohort[j]]),
    )
    order = {j: rank for rank, j in enumerate(pool, 1)}
    btc_ok = False
    for j, a in enumerate(cohort):
        symbol = names[a]
        if symbol == "BTC-USDT":
            plan["btc"] = [int(a)]
            btc_ok = bool(total[j] > 0)
        rows.append(
            {
                "symbol": symbol,
                "volume_rank": j + 1,
                "price": float(close[-1, a]),
                "hour": float(hour[a]),
                "median": float(median[a]),
                "week": float(total[j]),
                "absolute": float(absolute[j]),
                "relative": float(relative[j]),
                "rank": order.get(j, 0),
            }
        )
    if len(cohort) >= 20:
        plan["ungated"] = [int(cohort[j]) for j in pool[:2]]
        if btc_ok and np.median(total) > 0:
            plan["persistent"] = plan["ungated"].copy()
            plan["raw"] = [int(cohort[j]) for j in raw[:2]]
            plan["liquid"] = [int(i) for i in cohort[: len(plan["persistent"])]]
    return info, plan, rows
