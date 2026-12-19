"""Completed blocks and delayed USD funding context for unlevered spot rotation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from research_relay_study import digest, write
from research_spot_portfolio import midnight

HOUR = 3600
BLOCK = 6 * HOUR
DAY = 4
WEEK = 28
WARM = 112 * DAY
HIGH, LOW, CLOSE, Q, AGE = range(5, 10)
DATA = {
    "development": ("bitfinex", midnight("2017-01-02"), midnight("2020-12-28")),
    "validation": ("bitfinex", midnight("2020-12-28"), midnight("2024-01-01")),
    "test": ("kucoin", midnight("2024-01-01"), midnight("2026-12-14")),
    "replication": ("bitfinex", midnight("2024-01-01"), midnight("2026-12-14")),
    "earlier": ("bitfinex", midnight("2014-01-06"), midnight("2017-01-02")),
}
GROUPS = {
    "trend": (0,),
    "high": (1,),
    "dip": (2,),
    "trend_high": (0, 1),
    "trend_dip": (0, 2),
    "high_dip": (1, 2),
    "agree": (0, 1, 2),
    "all": (0, 1, 2),
}
MODES = ("none", "active", "easing")
POLICIES = ("hold", "trim", "share", "close")
LOOKBACK = {50: 10, 100: 20}


@dataclass(frozen=True)
class Panel:
    venue: str
    first: int
    bars: np.ndarray
    funding: np.ndarray

    @property
    def symbols(self) -> tuple[str, ...]:
        return (
            ("BTC", "LTC")
            if self.first == DATA["earlier"][1]
            else ("BTC", "ETH", "LTC")
        )

    @property
    def steps(self) -> int:
        return len(self.bars) - WARM

    def __post_init__(self):
        x = self.bars
        if (
            self.venue not in {"bitfinex", "kucoin"}
            or type(self.first) is not int
            or (self.first - DATA["test"][1]) % (WEEK * BLOCK)
            or self.steps <= 0
            or self.steps % WEEK
            or x.shape != (len(x), len(self.symbols), 10)
            or self.funding.shape != (len(x) // DAY, 2)
            or x.dtype != np.float64
            or self.funding.dtype != np.float64
            or np.isinf(x).any()
            or np.isinf(self.funding).any()
            or np.any(self.funding <= 0)
            or np.any(np.isnan(self.funding[:, 0]) != np.isnan(self.funding[:, 1]))
        ):
            raise ValueError("Invalid archive or period")
        valid = np.isfinite(x[:, :, CLOSE])
        if (
            np.any(np.isfinite(x[:, :, HIGH:]) != valid[:, :, None])
            or np.any(x[:, :, :AGE] <= 0)
            or np.any(np.isfinite(x[:, :, :5]) & ~valid[:, :, None])
            or np.any(x[:, :, CLOSE] > x[:, :, HIGH])
            or np.any(x[:, :, CLOSE] < x[:, :, LOW])
            or np.any(x[:, :, :5] > x[:, :, HIGH, None])
            or np.any(x[:, :, :5] < x[:, :, LOW, None])
            or np.any(x[:, :, AGE] < 0)
            or np.any(x[:, :, AGE] > 5)
            or np.any(x[:, :, AGE][valid] % 1)
            or np.any(
                (np.arange(1, 6)[None, None, :] == 5 - x[:, :, AGE, None])
                & ~np.isfinite(x[:, :, :5])
            )
            or np.any(
                (np.arange(1, 6)[None, None, :] > 5 - x[:, :, AGE, None])
                & np.isfinite(x[:, :, :5])
            )
        ):
            raise ValueError("Inconsistent spot bars")
        x.flags.writeable = False
        self.funding.flags.writeable = False


@dataclass(frozen=True)
class Rule:
    slow: int
    method: str
    regime: str
    seats: int
    policy: str

    def __post_init__(self):
        if (
            type(self.slow) is not int
            or self.slow not in LOOKBACK
            or self.method not in GROUPS
            or self.regime not in MODES
            or type(self.seats) is not int
            or self.seats not in (1, 3)
            or self.policy not in POLICIES
        ):
            raise ValueError("Unregistered allocation")


def grid():
    for args in product(LOOKBACK, GROUPS, MODES, (1, 3), POLICIES):
        yield Rule(*args)


def match(key: str, p: Panel):
    if DATA[key] != (p.venue, p.first, p.first + BLOCK * p.steps):
        raise ValueError("Unexpected panel window")


def save(root: Path, key: str, p: Panel, inputs: dict):
    match(key, p)
    f = root / (key + ".npz")
    if f.exists() or f.with_suffix(".json").exists():
        raise FileExistsError("Use a new archive")
    np.savez_compressed(f, bars=p.bars, funding=p.funding, first=p.first, venue=p.venue)
    write(f.with_suffix(".json"), {"sha": digest(f), "inputs": inputs})


def verify(root: Path, key: str) -> str:
    if key not in DATA:
        raise ValueError("Unknown panel")
    f = root / (key + ".npz")
    h = json.loads(f.with_suffix(".json").read_bytes())["sha"]
    if digest(f) != h:
        raise ValueError("Changed prices")
    return h


def load(root: Path, key: str) -> Panel:
    verify(root, key)
    with np.load(root / (key + ".npz"), allow_pickle=False) as z:
        if (
            set(z.files) != {"venue", "first", "funding", "bars"}
            or z["first"].shape
            or z["first"].dtype.kind != "i"
        ):
            raise ValueError("Unexpected archive format")
        p = Panel(z["venue"].item(), z["first"].item(), z["bars"], z["funding"])
    match(key, p)
    return p


@dataclass(frozen=True)
class Features:
    entries: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]
    leave: dict[int, np.ndarray]
    strength: np.ndarray
    valid: np.ndarray
    context: dict[str, np.ndarray]
    turnover: np.ndarray


@dataclass(frozen=True)
class Orders:
    queue: list[tuple[int, ...]]
    leave: np.ndarray


def window(price: np.ndarray, n: int, end: int, count: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(price, n, axis=0)[
        end - n : end - n + count
    ]


def funding(x: np.ndarray, days: int, lag: int) -> dict[str, np.ndarray]:
    if lag not in (2, 6):
        raise ValueError("Unregistered delay")
    end = WARM // DAY - lag + 1
    rate = window(x[:, 0], 70, end, days)
    vol = window(x[:, 1], 70, end, days)
    valid = np.isfinite(rate).all(1) & np.isfinite(vol).all(1)
    active = (
        valid
        & (rate[:, -1] <= np.quantile(rate[:, :56], 0.9, axis=1))
        & (vol[:, -14:].mean(1) > vol[:, :56].mean(1))
    )
    easing = (
        np.isfinite(rate[:, -35:]).all(1)
        & np.isfinite(vol[:, -35:]).all(1)
        & (rate[:, -7:].mean(1) < rate[:, -35:-7].mean(1))
        & (vol[:, -7:].mean(1) >= vol[:, -35:-7].mean(1) * 0.5)
    )
    return {
        "none": np.ones(days * DAY, bool),
        "active": np.repeat(active, DAY),
        "easing": np.repeat(easing, DAY),
    }


def features(p: Panel, lag: int) -> Features:
    t = p.steps
    x = p.bars
    price = x[:, :, CLOSE]
    last = price[WARM - 1 : -1]
    high = window(x[:, :, HIGH], 14 * DAY, WARM - 1, t).max(2)
    low = window(x[:, :, LOW], 7 * DAY, WARM - 1, t).min(2)
    old = price[WARM - 1 - 14 * DAY : -1 - 14 * DAY]
    strength = last / old - 1
    volume = window(x[:, :, Q], DAY, WARM, t).sum(2)
    valid = (x[WARM - 1 : -1, :, AGE] == 0) & (volume >= 1e5) & np.isfinite(strength)
    entries = {}
    leave = {}
    for slow, fast in LOOKBACK.items():
        long = window(price, slow * DAY, WARM, t).mean(2)
        short = window(price, fast * DAY, WARM, t).mean(2)
        ready = (
            np.isfinite(long)
            & np.isfinite(short)
            & np.isfinite(high)
            & np.isfinite(low)
        )
        trend = (short > long) & (last >= long * 1.02)
        breakout = last > high
        dip = (
            (short > long)
            & (last > long)
            & (last <= 0.98 * price[WARM - 1 - DAY : -1 - DAY])
            & (last > price[WARM - 2 : -2])
        )
        entries[slow] = (trend & ready, breakout & ready, dip & ready)
        leave[slow] = (
            (~ready) | (short < 0.99 * long) | (last < 0.98 * long) | (last < low)
        )
    return Features(
        entries, leave, strength, valid, funding(p.funding, t // DAY, lag), volume
    )


def decisions(f: Features, r: Rule) -> Orders:
    groups = GROUPS[r.method]
    votes = np.sum([f.entries[r.slow][i] for i in groups], axis=0)
    allowed = (
        (votes >= (2 if r.method == "agree" else 1))
        & f.valid
        & f.context[r.regime][:, None]
        & ~f.leave[r.slow]
    )
    queue = []
    for t, row in enumerate(allowed.tolist()):
        assets = [i for i, yes in enumerate(row) if yes]
        assets.sort(key=lambda i: (-votes[t, i], -f.strength[t, i], i))
        queue.append(tuple(assets))
    return Orders(queue, f.leave[r.slow])
