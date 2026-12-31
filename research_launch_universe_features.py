"""Full spot cross-sections at hourly cuts. Observations are prior-only.

The union of all names fixes column indexes, never eligibility. A listing
must earn a complete trailing 169-hour record at that decision.
"""

from __future__ import annotations

import hashlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_source import DAY, origin
from research_launch_universe_data import day, label

HOUR = 12
AFTER = 25 * HOUR
LOOKBACK = 169 * HOUR
START = origin("2025-07-01")
STOP = origin("2026-07-01")
FIRST = START - 30 * DAY
OBSERVED = START - 528 * HOUR
BLOCK = 7 * DAY
TIME = (
    "tick",
    "asset",
    "group",
    "price",
    "hour",
    "limit",
    "daily",
    "ratio",
    "r6",
    "r24",
    "location",
)


def range_for(t: int):
    if not FIRST <= t < STOP:
        raise ValueError("outside source calendar")
    di, idx = divmod(t - FIRST + 5 * HOUR, DAY)
    return (date(2025, 6, 1) + timedelta(days=int(di))).isoformat(), idx


def hours(a: np.ndarray):
    if a.ndim != 3 or a.shape[2] != 6 or not len(a) or len(a) % HOUR:
        raise ValueError("bad hourly alignment")
    b = a.reshape(len(a) // HOUR, HOUR, a.shape[1], 6)
    return np.stack(
        (
            b[:, -1, :, 3],
            b[:, :, :, 1].max(axis=1),
            b[:, :, :, 2].min(axis=1),
            b[:, :, :, 5].sum(axis=1),
            (b[:, :, :, 4] > 0).sum(axis=1),
            b[:, -1, :, 4],
        ),
        axis=2,
    )


def placebo(t, names, ids):
    return min(
        (int(i) for i in ids),
        key=lambda i: hashlib.sha256(f"v26|{t}|{names[i]}".encode("ascii")).digest(),
        default=-1,
    )


def screen(t: int, names: tuple[str, ...], h: np.ndarray):
    if t % HOUR or h.shape != (169, len(names), 6):
        raise ValueError("screen needs exactly 169 past hours")
    price, high, low, turn, live, last = h[-1].T
    daily = h[-24:, :, 3].sum(axis=0)
    full = np.isfinite(h[:, :, 3]).all(axis=0)
    eligible = full & (turn >= 20000) & (daily >= 500000) & (live >= 10) & (last > 0)
    ids = np.flatnonzero(eligible)
    median = np.median(h[:-1, :, 3][:, ids], axis=0)
    positive = median > 0
    ids = ids[positive]
    ratio = turn[ids] / median[positive]
    r6 = price[ids] / h[-7, ids, 0] - 1
    r24 = price[ids] / h[-25, ids, 0] - 1
    breadth = int((r24 > 0).sum())
    btc = names.index("BTC-USDT") if "BTC-USDT" in names else -1
    broad = (
        len(ids) >= 20 and 2 * breadth > len(ids) and bool((r24[ids == btc] > 0).any())
    )
    market = float(np.median(r6)) if len(ids) else 0.0
    spread = abs(r6 - market)
    radius = float(np.median(spread)) if len(ids) else 0.0
    distance = high[ids] - low[ids]
    location = np.divide(
        price[ids] - low[ids],
        distance,
        out=np.full(len(ids), np.nan),
        where=distance > 0,
    )
    top = location >= 0.5
    quiet = spread <= radius
    shock = ratio >= 2.0
    group = (int(broad) + 2 * shock + 4 * quiet + 8 * top).astype(np.int8)
    pool = np.flatnonzero(group == 15)
    leader = -1
    if len(pool):
        j = pool[np.argmax(ratio[pool])]
        group[j] += 16
        leader = int(ids[j])
    z = {
        "tick": np.full(len(ids), t, np.int64),
        "asset": ids.astype(np.int32),
        "group": group,
        "price": price[ids],
        "hour": turn[ids],
        "limit": 0.001 * turn[ids],
        "daily": daily[ids],
        "ratio": ratio,
        "r6": r6,
        "r24": r24,
        "location": location,
    }
    cut = {
        "tick": t,
        "complete": int(full.sum()),
        "liquid": len(ids),
        "rising": breadth,
        "broad": int(broad),
        "btc": btc if btc in ids else -1,
        "market6": market,
        "radius": radius,
        "shock": int(shock.sum()),
        "quiet": int(quiet.sum()),
        "upper": int(top.sum()),
        "joint": int((shock & quiet & top).sum()),
        "leader": leader,
        "placebo": placebo(t, names, ids),
    }
    return z, cut


class Tile:
    def __init__(self, start, stop, names, a):
        require(
            0 < stop - start <= BLOCK
            and start % HOUR == stop % HOUR == 0
            and tuple(sorted(set(names))) == names
            and a.shape == (LOOKBACK + stop - start + AFTER, len(names), 6),
            "bad quote tile",
        )
        self.start = start
        self.stop = stop
        self.names = names
        self.raw = a
        self.raw.flags.writeable = False
        self.hourly = hours(a[:-AFTER])

    def _index(self, t):
        if not (self.start <= t < self.stop and t % HOUR == 0):
            raise ValueError("not a decision time")
        return t - self.start

    def decision(self, t):
        j = self._index(t) // HOUR
        return screen(t, self.names, self.hourly[j : j + 169])

    def forward(self, t, n):
        j = LOOKBACK + self._index(t)
        require(0 < n <= AFTER and t + n <= STOP, "unresolved future")
        return self.raw[j : j + n]


def tiles(root: Path, manifest: dict, start: int = OBSERVED, stop: int = STOP):
    require(
        OBSERVED <= start < stop <= STOP and start % HOUR == stop % HOUR == 0,
        "invalid partition",
    )
    names = tuple(manifest["active"])
    require("BTC-USDT" in names, "missing market reference")
    lookup = {k: j for j, k in enumerate(names)}
    tail = None
    current = ""
    arr = np.empty(0)
    left = np.empty(0, int)
    right = np.empty(0, int)
    for t in range(start, stop, BLOCK):
        until = min(t + BLOCK, stop)
        origin_tick = t - LOOKBACK
        a = np.full((LOOKBACK + until - t + AFTER, len(names), 6), np.nan)
        pos = origin_tick
        if tail is not None:
            a[: len(tail)] = tail
            pos += len(tail)
            tail = None
        while pos < min(until + AFTER, STOP):
            tag, j = range_for(pos)
            if current != tag:
                keys, arr = day(root, tag, manifest["sha256"][label(tag)])
                current = tag
                left = np.array([i for i, k in enumerate(keys) if k in lookup], int)
                right = np.array([lookup[keys[i]] for i in left], int)
            take = min(DAY - j, until + AFTER - pos, STOP - pos)
            x = pos - origin_tick
            a[x : x + take, right] = arr[j : j + take, left]
            pos += take
        yield Tile(t, until, names, a)
        if until < stop:
            tail = a[-(LOOKBACK + AFTER) :].copy()
        del a
