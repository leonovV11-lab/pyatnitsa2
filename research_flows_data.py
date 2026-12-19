"""Inputs for delayed U.S. ETF fund flows and risk-balanced spot allocations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_experts_data import CLOSE, DAY, HIGH, INTRADAY, LOW, MARK, WARM, Market, Q
from research_joint_data import END, TEST, market, test_window
from research_options_data import verified
from research_spot_portfolio import midnight

NAMES = (
    "ADA",
    "AVAX",
    "BCH",
    "BTC",
    "DOT",
    "ETH",
    "LINK",
    "LTC",
    "SOL",
    "UNI",
    "XLM",
    "XRP",
)
START = midnight("2024-07-01")
LAG = 4
PERIOD = 20
SAMPLES = ("bitstamp", "mirror", "wide")
WEEK = 7 * DAY


@dataclass(frozen=True)
class Flow:
    days: np.ndarray
    x: np.ndarray

    def __post_init__(self):
        if (
            self.days.ndim != 1
            or self.days.dtype != np.int64
            or not len(self.days)
            or (int(self.days[0]) - TEST) % DAY
            or np.any(np.diff(self.days) != DAY)
            or self.x.shape != (len(self.days), 2)
            or self.x.dtype != np.float64
            or np.isinf(self.x).any()
        ):
            raise ValueError("Invalid calendar of daily fund flows")
        self.x.flags.writeable = False
        self.days.flags.writeable = False


def aligned(v: Flow, t: int, delay: int) -> tuple[np.ndarray, np.ndarray]:
    """Dates are labels in UTC+3. Thursday is the latest usable observation on a Monday."""
    if delay not in (0, 7) or (t - TEST) % WEEK:
        raise ValueError("Unregistered publication lag or weekday")
    cut = t - (LAG + delay) * DAY
    past = int(np.searchsorted(v.days, cut, side="right"))
    scores = np.full(2, np.nan)
    last = np.zeros(2, dtype=np.int64)
    for k in (0, 1):
        ids = np.flatnonzero(np.isfinite(v.x[:past, k]))[-PERIOD:]
        if not len(ids):
            continue
        last[k] = v.days[ids[-1]]
        if (
            len(ids) != PERIOD
            or last[k] < cut - 7 * DAY
            or v.days[ids[0]] < cut - 39 * DAY
        ):
            continue
        q = v.x[ids, k]
        denom = np.abs(q).sum()
        scores[k] = q.sum() / denom if denom else 0.0
    return scores, last


def candles(hourly: np.ndarray) -> np.ndarray:
    """A zero-volume hour is not a fill. Require an active final hour for a closing mark."""
    if (
        hourly.ndim != 3
        or hourly.shape[1:] != (len(NAMES), 5)
        or hourly.dtype != np.float64
        or not len(hourly)
        or len(hourly) % 24
        or np.isinf(hourly).any()
    ):
        raise ValueError("Invalid Bitstamp calendar or fields")
    mask = np.isfinite(hourly[:, :, 0])
    if (
        np.any(np.isfinite(hourly) != mask[:, :, None])
        or np.any(hourly <= 0)
        or np.any(hourly[:, :, 1] < np.maximum(hourly[:, :, 0], hourly[:, :, 3]))
        or np.any(hourly[:, :, 2] > np.minimum(hourly[:, :, 0], hourly[:, :, 3]))
    ):
        raise ValueError("Invalid hourly volume or price range")
    h = hourly.reshape(-1, 24, len(NAMES), 5)
    y = np.full((len(h), len(NAMES), 9), np.nan)
    y[:, :, :3] = h[:, 1:6:2, :, 0].transpose(0, 2, 1)
    y[:, :, MARK] = h[:, -1, :, 3]
    present = np.isfinite(y[:, :, MARK])
    y[:, :, CLOSE] = y[:, :, MARK]
    y[:, :, HIGH] = np.max(
        h[:, :, :, 1], axis=1, where=np.isfinite(h[:, :, :, 1]), initial=-np.inf
    )
    y[:, :, LOW] = np.min(
        h[:, :, :, 2], axis=1, where=np.isfinite(h[:, :, :, 2]), initial=np.inf
    )
    y[:, :, Q] = np.nansum(h[:, :, :, 4], axis=1)
    y[:, :, HIGH:MARK][~present] = np.nan
    for i in range(23):
        a = h[:, i, :, 3]
        np.copyto(y[:, :, INTRADAY], a, where=~present & np.isfinite(a))
    return y


@dataclass(frozen=True)
class Stamp(Market):
    def __post_init__(self):
        x = self.x
        if (
            self.venue != "bitstamp"
            or self.names != NAMES
            or type(self.first) is not int
            or (self.first - TEST) % WEEK
            or self.days <= 0
            or self.days % 7
            or x.shape != (len(x), len(NAMES), 9)
            or x.dtype != np.float64
            or np.isinf(x).any()
            or np.any(x <= 0)
        ):
            raise ValueError("Invalid Bitstamp spot panel")
        complete = np.isfinite(x[:, :, MARK])
        if (
            np.any(np.isfinite(x[:, :, HIGH:MARK]) != complete[:, :, None])
            or np.any(np.isfinite(x[:, :, INTRADAY]) & complete)
            or np.any((x[:, :, CLOSE] != x[:, :, MARK]) & complete)
            or np.any(x[:, :, CLOSE] > x[:, :, HIGH])
            or np.any(x[:, :, CLOSE] < x[:, :, LOW])
            or np.any(x[:, :, :3] < x[:, :, LOW, None])
            or np.any(x[:, :, :3] > x[:, :, HIGH, None])
        ):
            raise ValueError("Invalid daily range or valuation")
        x.flags.writeable = False


def load_spot(root: Path) -> Stamp:
    f = root / "bitstamp.npz"
    verified(f)
    with np.load(f, allow_pickle=False) as t:
        if (
            set(t.files) != {"first", "names", "x"}
            or t["first"].shape
            or t["first"].dtype.kind != "i"
            or t["names"].dtype.kind != "U"
        ):
            raise ValueError("Wrong USD spot archive")
        v = Stamp("bitstamp", t["first"].item(), tuple(t["names"].tolist()), t["x"])
    if v.first != TEST or len(v.x) != WARM + (END - TEST) // DAY:
        raise ValueError("Incorrect test weeks")
    return v


def load_flows(root: Path) -> Flow:
    f = root / "funds.npz"
    verified(f)
    with np.load(f, allow_pickle=False) as t:
        if set(t.files) != {"days", "x"}:
            raise ValueError("Unexpected fund flow archive")
        v = Flow(t["days"], t["x"])
    if v.days[0] != START or v.days[-1] != END - 4 * DAY:
        raise ValueError("Missing fund flow history")
    return v


def sample(root: Path, tag: str) -> Market:
    if tag not in SAMPLES:
        raise ValueError("Unknown panel")
    if tag == "bitstamp":
        return load_spot(root)
    m = test_window(market(root.resolve().parent.parent / "joint" / "data"))
    if tag == "wide":
        return m
    return Market("binance", m.first, NAMES, m.x[:, [m.names.index(k) for k in NAMES]])
