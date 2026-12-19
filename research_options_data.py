"""Option-implied risk series and venue-specific public spot panels, never account data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_breadth_data import HOUR, aggregate
from research_experts_data import (
    CLOSE,
    DAY,
    HIGH,
    INTRADAY,
    LOW,
    MARK,
    WARM,
    Market,
    fold,
)
from research_experts_data import (
    load as previous_sample,
)
from research_relay_data import HISTORY, read
from research_relay_study import digest, write
from research_spot_portfolio import midnight

START = midnight("2024-01-01")
END = midnight("2026-12-14")
EARLY = midnight("2022-01-03")
NAMES = tuple(
    sorted(
        [
            "BTC",
            "ETH",
            "XRP",
            "SOL",
            "BNB",
            "LINK",
            "DOGE",
            "MATIC",
            "ARB",
            "RUNE",
            "LTC",
            "WLD",
            "TRB",
            "AVAX",
            "TRX",
            "BCH",
            "OP",
            "LOOM",
            "ADA",
            "SUI",
        ]
    )
)
SAMPLES = ("bitget", "kucoin", "wide", "earlier")


@dataclass(frozen=True)
class Surface:
    first: int
    x: np.ndarray

    def __post_init__(self):
        if (
            type(self.first) is not int
            or self.first % HOUR
            or self.x.ndim != 2
            or self.x.shape[1] != 2
            or not len(self.x)
            or self.x.dtype != np.float64
            or np.isinf(self.x).any()
            or np.any(self.x <= 0)
        ):
            raise ValueError("Invalid implied-volatility data")
        self.x.flags.writeable = False


def asof(v: Surface, stamp: int, delay: int) -> np.ndarray:
    """The most recent candle ends an hour before the decision, plus any extra buffer."""
    index, rem = divmod(stamp - v.first, HOUR)
    i = index - 2 - delay
    if delay not in (0, 24) or rem or i < 168 or i >= len(v.x):
        raise ValueError("Outside registered index range or buffer")
    return v.x[[i, i - 168]]


@dataclass(frozen=True)
class Bitget(Market):
    """Same execution convention as the previous portfolio experiment, with explicit venue checks."""

    def __post_init__(self):
        x = self.x
        if (
            self.venue != "bitget"
            or type(self.first) is not int
            or (self.first - START) % (7 * DAY)
            or self.days <= 0
            or self.days % 7
            or tuple(sorted(set(self.names))) != self.names
            or not {"BTC", "ETH", "LTC"}.issubset(self.names)
            or any(not s.isalnum() or len(s) > 40 for s in self.names)
            or x.dtype != np.float64
            or x.shape != (len(x), len(self.names), 9)
            or np.isinf(x).any()
            or np.any(x <= 0)
        ):
            raise ValueError("Unexpected Bitget panel")
        complete = np.isfinite(x[:, :, CLOSE])
        rows = x[complete]
        if (
            np.any(np.isfinite(x[:, :, HIGH:MARK]) != complete[:, :, None])
            or np.any(np.isfinite(x[:, :, MARK]) & np.isfinite(x[:, :, INTRADAY]))
            or not np.isfinite(rows[:, :INTRADAY]).all()
            or np.any(rows[:, CLOSE] != rows[:, MARK])
            or np.any(rows[:, HIGH] < rows[:, [0, 1, 2, CLOSE]].max(axis=1))
            or np.any(rows[:, LOW] > rows[:, [0, 1, 2, CLOSE]].min(axis=1))
        ):
            raise ValueError("Inconsistent daily observations")
        self.x.flags.writeable = False


def save(root: Path, tag: str, values: dict, meta: dict) -> None:
    if tag not in ("bitget", "index"):
        raise ValueError("Unexpected snapshot")
    f = root / (tag + ".npz")
    if f.with_suffix(".json").exists():
        raise FileExistsError("Use fresh snapshot names")
    with f.open("xb") as stream:
        np.savez_compressed(stream, **values)
    write(f.with_suffix(".json"), {"sha": digest(f), "sources": meta})


def verified(f: Path) -> str:
    sha = digest(f)
    if json.loads(f.with_suffix(".json").read_bytes())["sha"] != sha:
        raise ValueError("Local snapshot has changed")
    return sha


def load_index(root: Path) -> Surface:
    f = root / "index.npz"
    verified(f)
    with np.load(f, allow_pickle=False) as t:
        if (
            set(t.files) != {"first", "x"}
            or t["first"].shape
            or t["first"].dtype.kind != "i"
        ):
            raise ValueError("Unexpected index format")
        v = Surface(t["first"].item(), t["x"])
    asof(v, EARLY, 24)
    asof(v, END - 7 * DAY, 0)
    return v


def load_spot(root: Path) -> Bitget:
    f = root / "bitget.npz"
    verified(f)
    with np.load(f, allow_pickle=False) as t:
        if (
            set(t.files) != {"first", "names", "x"}
            or t["first"].shape
            or t["first"].dtype.kind != "i"
            or t["names"].dtype.kind != "U"
        ):
            raise ValueError("Unexpected cash format")
        m = Bitget("bitget", t["first"].item(), tuple(t["names"].tolist()), t["x"])
    if m.first != START or m.first + m.days * DAY != END or m.names != NAMES:
        raise ValueError("Incorrect Bitget dates or list")
    return m


def benchmark(root: Path, year: int) -> Market:
    """Use only the two previously collected, calendar-specific cohorts available before 2024."""
    if year not in (1, 2):
        raise ValueError("Unexpected historical panel")
    f = root.resolve().parent.parent / "data" / f"y{year}.npz"
    verified(f)
    p = read(f)
    if (
        p.first != EARLY + (year - 1) * 364 * DAY
        or p.weeks != 52
        or len(p.symbols) != 20
    ):
        raise ValueError("Changed prehistory")
    names = tuple(sorted(p.symbols))
    out = np.full((364 + WARM, len(names), 9), np.nan)
    for i, name in enumerate(names):
        x = p.x[:, p.symbols.index(name)][:, [0, 1, 2, 3, 5, 6]]
        inactive = (x[:, 4] <= 0) | ~np.isfinite(x[:, 4])
        x[inactive] = np.nan
        out[WARM - HISTORY // 24 :, i] = fold(aggregate(x)[:, None])[:, 0]
    return Market("binance", p.first, names, out)


def sample(root: Path, tag: str) -> Market:
    if tag not in SAMPLES:
        raise ValueError("Unexpected panel")
    if tag == "bitget":
        return load_spot(root)
    m = previous_sample(
        root.resolve().parent.parent / "experts" / "data",
        "test" if tag == "kucoin" else tag,
    )
    if tag == "kucoin":
        return Market(
            m.venue, m.first, NAMES, m.x[:, [m.names.index(c) for c in NAMES]]
        )
    if tag == "earlier":
        first, rem = divmod(EARLY - m.first, DAY)
        if rem or first < 0 or m.first + m.days * DAY != START:
            raise ValueError("Incomplete early panel")
        return Market(m.venue, EARLY, m.names, m.x[first:])
    return m
