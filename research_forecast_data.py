"""Read-only spot tapes. Monday timestamps are seconds since epoch at midnight UTC+3."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_experts_data import CLOSE, DAY, HIGH, INTRADAY, LOW, MARK, WARM, Market
from research_relay_study import digest
from research_spot_portfolio import midnight

FIRST = midnight("2024-12-30")
WEEK = 7 * DAY
VENUES = ("binance", "bybit", "kucoin", "okx")
COMMON = 102
EXTRA = 103
LOOKBACK = 29
HOUR = 3600


@dataclass(frozen=True)
class Panel(Market):
    """Adds venues to the research tape without modifying the execution engine."""

    def __post_init__(self):
        x = self.x
        if (
            self.venue not in VENUES
            or type(self.first) is not int
            or (self.first - FIRST) % WEEK
            or not isinstance(self.names, tuple)
            or tuple(sorted(set(self.names))) != self.names
            or not {"BTC", "ETH"}.issubset(self.names)
            or any(not name.isalnum() or len(name) > 40 for name in self.names)
            or x.ndim != 3
            or x.shape != (len(x), len(self.names), 9)
            or x.dtype != np.float64
            or self.days <= 0
            or self.days % 7
        ):
            raise ValueError("Invalid venue, calendar, symbols or dimensions")
        complete = np.isfinite(x[:, :, CLOSE])
        if (
            np.isinf(x).any()
            or np.any(x <= 0)
            or np.any(np.isfinite(x[:, :, MARK]) & np.isfinite(x[:, :, INTRADAY]))
            or np.any(np.isfinite(x[:, :, HIGH:MARK]) != complete[:, :, None])
            or np.any((x[:, :, MARK] != x[:, :, CLOSE]) & complete)
            or np.any(x[:, :, MARK] > x[:, :, HIGH])
            or np.any(x[:, :, MARK] < x[:, :, LOW])
            or np.any(x[:, :, :3] < x[:, :, LOW, None])
            or np.any(x[:, :, :3] > x[:, :, HIGH, None])
        ):
            raise ValueError("Inconsistent spot prices or missing data markers")
        x.flags.writeable = False

    def index(self, stamp: int) -> int:
        w, off = divmod(stamp - self.first, WEEK)
        if off or w < 0 or w * 7 >= self.days:
            raise ValueError("Not a complete week on this tape")
        return WARM + 7 * w

    def section(self, first: int, weeks: int) -> Panel:
        start = self.index(first) - WARM
        if weeks <= 0 or start + weeks * 7 > self.days:
            raise ValueError("Partial horizon")
        return Panel(
            self.venue, first, self.names, self.x[start : start + WARM + weeks * 7]
        )


def past(p: Panel, stamp: int) -> np.ndarray:
    stop = p.index(stamp)
    return p.x[stop - LOOKBACK : stop]


def realized(p: Panel, stamp: int) -> np.ndarray:
    start = p.index(stamp)
    return p.x[start + 6, :, 0] / p.x[start, :, 1] - 1


def training_bounds(stamp: int) -> tuple[int, int, int, int]:
    if (stamp - FIRST) % WEEK:
        raise ValueError("Unaligned forecast")
    return stamp - 210 * WEEK, stamp - 54 * WEEK, stamp - 53 * WEEK, stamp - WEEK


def hashes(folder: Path) -> dict:
    meta = json.loads((folder / "manifest.json").read_bytes())
    if meta.get("version") != 1 or set(meta["panels"]) != set(VENUES):
        raise ValueError("Expected the four registered venues")
    found = {v: digest(folder / (v + ".npz")) for v in VENUES}
    if any(meta["panels"][v]["sha"] != found[v] for v in VENUES):
        raise ValueError("Spot input digest mismatch")
    return {**found, "manifest": digest(folder / "manifest.json")}


def load(folder: Path) -> dict[str, Panel]:
    hashes(folder)
    result = {}
    for venue in VENUES:
        with np.load(folder / (venue + ".npz"), allow_pickle=False) as d:
            if (
                set(d.files) != {"names", "x", "first"}
                or d["names"].ndim != 1
                or d["names"].dtype.kind != "U"
                or d["first"].shape
                or d["first"].dtype.kind != "i"
            ):
                raise ValueError("Invalid tape header")
            p = Panel(venue, d["first"].item(), tuple(d["names"].tolist()), d["x"])
        p.index(FIRST + (EXTRA - 1 if venue == "binance" else COMMON - 1) * WEEK)
        if venue == "binance":
            p.index(training_bounds(FIRST)[0])
        result[venue] = p
    return result
