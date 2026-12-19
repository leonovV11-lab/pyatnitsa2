"""Cross-sectional weekly ranking panels. Every transfer starts with the same warm history."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_experts_data import (
    CLOSE,
    DAY,
    HIGH,
    INTRADAY,
    LOW,
    MARK,
    WARM,
    Market,
    load,
)
from research_joint_data import END, TEST, market, test_window
from research_options_data import verified
from research_spot_portfolio import midnight

PERIOD = 104
START = midnight("2023-01-02")
WEEK = 7 * DAY
SAMPLES = ("bybit", "mirror", "kucoin", "wide")
NAMES = (
    "AAVE",
    "ADA",
    "APT",
    "ARB",
    "ARK",
    "AVAX",
    "BCH",
    "BLZ",
    "BNB",
    "BTC",
    "CFX",
    "CYBER",
    "DOGE",
    "DYDX",
    "ETH",
    "FET",
    "GALA",
    "HIFI",
    "INJ",
    "LINK",
    "LOOM",
    "LTC",
    "MATIC",
    "MKR",
    "OP",
    "PEPE",
    "RNDR",
    "RUNE",
    "SEI",
    "SOL",
    "STORJ",
    "SUI",
    "TRB",
    "TRX",
    "UNFI",
    "WLD",
    "XMR",
    "XRP",
)


@dataclass(frozen=True)
class Bybit(Market):
    def __post_init__(self):
        x = self.x
        if (
            self.venue != "bybit"
            or type(self.first) is not int
            or (self.first - TEST) % WEEK
            or self.days <= 0
            or self.days % 7
            or tuple(sorted(set(self.names))) != self.names
            or not {"BTC", "ETH", "LTC"}.issubset(self.names)
            or any(not s.isalnum() or len(s) > 40 for s in self.names)
            or x.shape != (len(x), len(self.names), 9)
            or x.dtype != np.float64
            or np.isinf(x).any()
            or np.any(x <= 0)
        ):
            raise ValueError("Invalid spot panel")
        complete = np.isfinite(x[:, :, CLOSE])
        if (
            np.any(np.isfinite(x[:, :, HIGH:MARK]) != complete[:, :, None])
            or np.any(np.isfinite(x[:, :, MARK]) & np.isfinite(x[:, :, INTRADAY]))
            or np.any((x[:, :, CLOSE] != x[:, :, MARK]) & complete)
            or np.any(x[:, :, CLOSE] > x[:, :, HIGH])
            or np.any(x[:, :, CLOSE] < x[:, :, LOW])
            or np.any(x[:, :, :3] < x[:, :, LOW, None])
            or np.any(x[:, :, :3] > x[:, :, HIGH, None])
        ):
            raise ValueError("Invalid marks")
        x.flags.writeable = False


def calendar(p: Market, begin: int, end: int) -> Market:
    i, a = divmod(begin - p.first, DAY)
    j, b = divmod(end - p.first, DAY)
    if a or b or i < 0 or j > p.days or i >= j or i % 7 or j % 7:
        raise ValueError("Incomplete or unaligned weeks")
    return type(p)(p.venue, begin, p.names, p.x[i : WARM + j])


def window(p: Market, w: int) -> Market:
    start = p.first + WEEK * w
    return calendar(p, start, start + WEEK)


def cohort(p: Market) -> Market:
    if not set(NAMES).issubset(p.names):
        raise ValueError("Identical names required")
    if p.names == NAMES:
        return p
    return type(p)(p.venue, p.first, NAMES, p.x[:, [p.names.index(k) for k in NAMES]])


def train(root: Path) -> Market:
    return calendar(
        market(root.resolve().parent.parent / "joint" / "data"), START, TEST
    )


def sample(root: Path, key: str) -> Market:
    base = root.resolve().parent.parent
    if key not in SAMPLES:
        raise ValueError("Unregistered sample")
    if key == "bybit":
        f = root / "bybit.npz"
        verified(f)
        with np.load(f, allow_pickle=False) as t:
            if (
                set(t.files) != {"first", "names", "x"}
                or t["first"].shape
                or t["first"].dtype.kind != "i"
                or t["names"].dtype.kind != "U"
            ):
                raise ValueError("Invalid Bybit file")
            v = Bybit("bybit", t["first"].item(), tuple(t["names"].tolist()), t["x"])
        if v.names != NAMES or v.first != TEST or v.first + DAY * v.days != END:
            raise ValueError("Different weeks or symbols")
        return v
    if key == "kucoin":
        return cohort(calendar(load(base / "experts" / "data", "test"), TEST, END))
    x = test_window(market(base / "joint" / "data"))
    return cohort(x) if key == "mirror" else x
