"""Cross-sectional spot test. Decisions use closed bars, paths are labels only."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isfinite, sqrt
from statistics import fmean, stdev

import numpy as np

from pressure_policy import DAY, FEE, IMPACT, MSK, WEEK

EPOCH = int(datetime(2024, 9, 1, tzinfo=UTC).timestamp())
START = int(datetime(2024, 9, 30, tzinfo=UTC).timestamp()) - MSK
END = START + 8 * WEEK
BUY = (1 + IMPACT) * (1 + FEE)
SELL = (1 - IMPACT) * (1 - FEE)
LOSS = 0.012
TARGET = 0.004


@dataclass(slots=True)
class Features:
    exists: np.ndarray
    ready: np.ndarray
    change: np.ndarray
    price: np.ndarray
    turnover: np.ndarray
    bounce: np.ndarray
    taker: np.ndarray
    flow: np.ndarray


def asset_features(x: np.ndarray) -> Features:
    """For k, only bars through the close of k are visible."""
    if x.ndim != 2 or x.shape[1] != 9 or len(x) < 17:
        raise ValueError("expected 17 or more aligned spot minutes")
    c = x[:, 3]
    exists = (c > 0) & np.isfinite(x).all(axis=1)
    active = exists & (x[:, 6] > 0) & (x[:, 5] > 0) & (x[:, 4] > 0)
    contiguous = np.zeros(len(c), bool)
    contiguous[16:] = (
        np.convolve(exists.astype(np.int16), np.ones(17, dtype=np.int16), mode="valid")
        == 17
    )
    turnover = np.zeros_like(c)
    turnover[15:] = np.convolve(
        np.where(exists[:-1], x[:-1, 5], 0.0), np.ones(15), mode="valid"
    )
    ready = (
        contiguous
        & (turnover >= 20_000)
        & active
        & np.roll(active, 1)
        & np.roll(active, 16)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        change = np.where(ready, np.roll(c, 1) / np.roll(c, 16) - 1, 0.0)
        bounce = np.where(ready, c / np.roll(c, 1) - 1, 0.0)
        taker = np.divide(x[:, 8], x[:, 5], out=np.zeros_like(c), where=active)
    flow = ready & (x[:, 6] >= 5) & (taker >= 0.55) & (bounce >= 0.0005) & (change < 0)
    return Features(exists, ready, change, c, turnover, bounce, taker, flow)


class Census:
    """Accumulate each minute separately. No symbol is ranked during this pass."""

    def __init__(self, size: int):
        self.size = size
        self.listed = np.zeros(size, dtype=np.int32)
        self.ready = np.zeros(size, dtype=np.int32)
        self.rising = np.zeros(size, dtype=np.int32)
        self.total = np.zeros(size)
        self.assets = 0

    def add(self, x: Features):
        if len(x.ready) != self.size:
            raise ValueError("misaligned assets")
        self.listed += x.exists
        self.ready += x.ready
        self.rising += x.change > 0
        self.total += np.clip(x.change, -0.05, 0.05)
        self.assets += 1


@dataclass(frozen=True, slots=True)
class Idea:
    asset: str
    stamp: int
    reference: float
    turnover: float
    change: float
    peers: float
    breadth: float
    taker: float
    bounce: float
    group: int


def events(asset: str, x: Features, census: Census, end: int) -> list[Idea]:
    """Second pass. Remove the current asset from both cross-sectional estimates."""
    if len(x.ready) != census.size:
        raise ValueError("misaligned clock")
    idx = np.flatnonzero(x.flow & (census.ready >= 31))
    idx = idx[EPOCH + (idx + 1) * 60 < end]
    n = census.ready[idx] - 1
    peers = (census.total[idx] - np.clip(x.change[idx], -0.05, 0.05)) / n
    breadth = (census.rising[idx] - (x.change[idx] > 0)) / n
    deficit = peers - x.change[idx]
    selected = deficit >= 0.005
    out = []
    for j in np.flatnonzero(selected):
        k = int(idx[j])
        group = (
            4 * int(breadth[j] >= 0.5)
            + 2 * int(deficit[j] >= 0.015)
            + int(x.taker[k] >= 0.70)
        )
        out.append(
            Idea(
                asset,
                EPOCH + (k + 1) * 60,
                float(x.price[k]),
                float(x.turnover[k]),
                float(x.change[k]),
                float(peers[j]),
                float(breadth[j]),
                float(x.taker[k]),
                float(x.bounce[k]),
                group,
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class Realised:
    status: str
    entry_at: int = 0
    exit_at: int = 0
    raw_buy: float = 0.0
    raw_sell: float = 0.0
    # One previous close per minute of holding, net of modeled liquidation costs.
    marks: tuple[float, ...] = field(default=(), repr=False)

    @property
    def filled(self) -> bool:
        return self.entry_at > 0

    @property
    def gross(self) -> float:
        if not self.filled:
            raise ValueError("no execution")
        return self.raw_sell / self.raw_buy - 1

    @property
    def net(self) -> float:
        if not self.filled:
            raise ValueError("no execution")
        return self.raw_sell * SELL / (self.raw_buy * BUY) - 1


def path(signal: Idea, x: np.ndarray, end: int) -> Realised:
    """Fixed future execution. This function never chooses or sizes a position."""
    i = (signal.stamp - EPOCH) // 60 + 1
    last = (end - EPOCH) // 60
    if i <= 0 or last > len(x) or signal.stamp % 60 or end % 60:
        raise ValueError("unaligned path")
    # i is the fill minute, not the decision minute.
    if i >= last - 31:
        return Realised("boundary")
    start = signal.stamp + 60

    def active(j: int) -> bool:
        return bool(x[j, 6] > 0 and x[j, 5] > 0 and x[j, 4] > 0)

    if not active(i):
        return Realised("inactive")
    mid = float(x[i, 0])
    if not (isfinite(mid) and mid > 0 and 0 < signal.reference):
        raise ValueError("invalid entry")
    if abs(mid / signal.reference - 1) > 0.0025 + 1e-12:
        return Realised("outside")
    stop = mid * BUY * (1 - LOSS) / SELL
    target = mid * BUY * (1 + TARGET) / SELL
    due = i + 30
    ceiling = float("inf")
    status = "time"
    marks = []
    for j in range(i, last):
        if not np.isfinite(x[j, :4]).all():
            # A gap while holding must never turn a loss into an omitted row.
            return Realised("writeoff", start, EPOCH + 60 * j, mid, 0.0, tuple(marks))
        if j >= due and active(j):
            price = min(float(x[j, 0]), ceiling)
            return Realised(status, start, EPOCH + 60 * j, mid, price, tuple(marks))
        if status == "time" and j + 2 <= due and active(j):
            if x[j, 2] <= stop:
                status, ceiling, due = "stop", stop, j + 2
            elif x[j, 1] >= target:
                status, ceiling, due = "target", target, j + 2
        marks.append(float(x[j, 3]) * SELL)
    # No active exit by study end. The final recorded mark is zero.
    marks[-1] = 0.0
    return Realised("writeoff", start, end, mid, 0.0, tuple(marks))


@dataclass(frozen=True, slots=True)
class Sample:
    known: int
    gross: float
    net: float


@dataclass(frozen=True, slots=True)
class Forecast:
    count: int
    days: int
    p_up: float | None = None
    p_win: float | None = None
    mean: float | None = None
    se: float | None = None
    adjusted: float | None = None
    q10: float | None = None
    q50: float | None = None
    q90: float | None = None

    @property
    def accepted(self) -> bool:
        return (
            self.count >= 30
            and self.days >= 20
            and self.adjusted is not None
            and isfinite(self.adjusted)
            and self.adjusted > 0
        )


def stats(samples: list[Sample], now: int) -> Forecast:
    """Only prior mature outcomes. Give each represented Moscow day one vote."""
    by_day: dict[int, list[Sample]] = defaultdict(list)
    for s in samples:
        if now - 28 * DAY <= s.known < now:
            if not (isfinite(s.net) and isfinite(s.gross)):
                raise ValueError("bad training outcome")
            by_day[(s.known + MSK) // DAY].append(s)
    if not by_day:
        return Forecast(0, 0)
    n = len(by_day)
    means = [fmean(o.net for o in series) for series in by_day.values()]
    mean = fmean(means)
    se = stdev(means) / sqrt(n) if n >= 2 else None
    up = fmean(fmean(o.gross > 0 for o in series) for series in by_day.values())
    win = fmean(fmean(o.net > 0 for o in series) for series in by_day.values())
    values = sorted(
        (o.net, 1.0 / (n * len(series))) for series in by_day.values() for o in series
    )
    grid = np.asarray(values, dtype=float)
    weights = grid[:, 1].cumsum()
    index = np.searchsorted(weights, [0.1, 0.5, 0.9])
    return Forecast(
        len(grid),
        n,
        up,
        win,
        mean,
        se,
        None if se is None else mean - se,
        *(float(k) for k in grid[index, 0]),
    )
