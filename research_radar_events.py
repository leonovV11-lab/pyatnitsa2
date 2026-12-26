"""One-minute proxies for continuous quote alerts and their forward returns.

Rows are spot OHLC, base volume and quote turnover. The two fitted statistics
are distinct: any price appreciation and a positive result after costs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from math import inf, isfinite

import numpy as np

from research_crossspot_signals import DAY, MSK, Forecast, Sample, stats
from research_radar_data import WARMUP

BUY = 1.0015 * 1.002
SELL = 0.9985 * 0.998
RATE = SELL / BUY
WAIT = 6
LIMIT = 9
ADVANCE = 5


@dataclass(frozen=True, slots=True)
class Outcome:
    state: str
    entry: int = 0
    exit: int = 0
    buy: float = 0.0
    sell: float = 0.0
    marks: tuple[float, ...] = ()

    @property
    def gross(self):
        return self.sell / self.buy - 1 if self.entry else None

    @property
    def net(self):
        return self.sell * SELL / (self.buy * BUY) - 1 if self.entry else None


@dataclass(slots=True)
class Observation:
    asset: str
    stamp: int
    reference: float
    turnover: float
    move: float
    fast: bool
    elevated: bool
    self_up: bool
    actual: Outcome
    prompt: Outcome
    slow: Outcome
    group: int = -1
    breadth: float | None = None
    forecast: Forecast = field(default_factory=lambda: Forecast(0, 0))

    def priority(self):
        value = self.forecast.adjusted
        return (inf if value is None else -value, -self.move, self.asset)


def execution(x: np.ndarray, k: int, delay: int, origin: int) -> Outcome:
    """At close k, an order scheduled for open k+1+delay. No intra-bar best prices."""
    if k < 0 or k >= len(x) or delay not in (0, 1, 3):
        raise ValueError("invalid delay or index")
    i = k + 1 + delay
    if len(x) - i <= LIMIT:
        return Outcome("boundary")
    if not (x[i, 5] > 0 and x[i, 4] > 0):
        return Outcome("inactive")
    buy = float(x[i, 0])
    if not (isfinite(buy) and buy > 0 and x[k, 3] > 0):
        raise ValueError("invalid opening price")
    if abs(buy / x[k, 3] - 1) > 0.0025 + 1e-12:
        return Outcome("outside")
    entry = origin + 60 * i
    marks = []
    for j in range(i, len(x)):
        if not np.isfinite(x[j, :4]).all():
            return Outcome("writeoff", entry, origin + 60 * j, buy, 0.0, tuple(marks))
        if j >= i + ADVANCE and x[j, 4] > 0 and x[j, 5] > 0:
            return Outcome(
                "sold", entry, origin + 60 * j, buy, float(x[j, 0]), tuple(marks)
            )
        marks.append(float(x[j, 3]) * SELL)
    marks[-1] = 0.0
    return Outcome("writeoff", entry, origin + 60 * len(x), buy, 0.0, tuple(marks))


def screen(asset: str, x: np.ndarray, origin: int):
    if x.ndim != 2 or x.shape[1] != 6 or len(x) < 16 or origin % 60 != 0:
        raise ValueError("invalid grid")
    valid = np.isfinite(x).all(axis=1) & (x[:, 3] > 0)
    active = valid & (x[:, 4] > 0) & (x[:, 5] > 0)
    windows = np.lib.stride_tricks.sliding_window_view
    turnover = np.zeros(len(x), dtype=float)
    turnover[15:] = windows(x[:-1, 5], 15).sum(axis=1)
    ready = np.zeros(len(x), dtype=bool)
    ready[15:] = (
        windows(valid, 16).all(axis=1)
        & windows(active, 6)[10:].all(axis=1)
        & (turnover[15:] >= 20_000)
    )
    indexes = np.flatnonzero(ready)
    c = x[:, 3]
    fast = np.zeros_like(turnover)
    slow = np.zeros_like(turnover)
    fast[indexes] = RATE * (c[indexes] / c[indexes - 1]) - 1
    slow[indexes] = RATE * (c[indexes] / c[indexes - 5]) - 1
    advances = np.zeros(len(x), dtype=bool)
    advances[indexes] = c[indexes] > c[indexes - 5]
    signal = np.maximum(fast, slow) >= 0.001
    rising = signal & ~np.roll(signal, 1)
    marks = []
    prior = -WAIT
    # The final close occurs at end, outside [start,end).
    for z in np.flatnonzero(rising[:-1]):
        k = int(z)
        if k - prior < WAIT:
            continue
        prior = k
        marks.append(
            Observation(
                asset,
                origin + (k + 1) * 60,
                float(c[k]),
                float(turnover[k]),
                float(max(fast[k], slow[k])),
                bool(fast[k] >= 0.001),
                bool(x[k, 5] > turnover[k] / 5),
                bool(advances[k]),
                execution(x, k, 1, origin),
                execution(x, k, 0, origin),
                execution(x, k, 3, origin),
            )
        )
    return (valid, ready, advances, signal, rising), marks


def scan(panel):
    start, end = panel.start, panel.end
    origin = start - WARMUP
    if not panel.names or len(set(panel.names)) != len(panel.names):
        raise ValueError("duplicate or missing assets")
    count = (end - origin) // 60
    census = np.zeros((count, 5), dtype=np.int32)
    region = slice(WARMUP // 60 - 1, count - 1)
    rows = []
    actors = []
    for i, s in enumerate(sorted(panel.names), 1):
        x = panel.load(s)
        if len(x) != count:
            raise ValueError("incomplete market")
        parts, found = screen(s, x, origin)
        for j, a in enumerate(parts):
            census[:, j] += a
        rows.extend(found)
        actors.append(
            {
                "asset": s,
                "available": int(parts[0][region].sum()),
                "comparable": int(parts[1][region].sum()),
                "observations": sum(v.stamp >= start for v in found),
            }
        )
        if i % 50 == 0:
            print(
                panel.venue,
                "markets",
                i,
                len(panel.names),
                "including warm-up",
                len(rows),
                flush=True,
            )
    # Only after collecting all symbols do we calculate peer breadth. An asset
    # never supplies its own peers. An isolated asset cannot get a forecast.
    for item in rows:
        k = (item.stamp - origin) // 60 - 1
        peers = int(census[k, 1]) - 1
        if peers > 0:
            item.breadth = (int(census[k, 2]) - int(item.self_up)) / peers
            item.group = (
                4 * int(item.fast) + 2 * int(item.breadth >= 0.5) + int(item.elevated)
            )
    return sorted(rows, key=lambda r: (r.stamp, r.asset)), actors, census[region]


def train(rows: list[Observation], start: int, end: int):
    if (start + MSK) % DAY or end <= start or (end - start) % DAY:
        raise ValueError("incomplete calendar")
    past: dict[tuple[int, int], list[Sample]] = defaultdict(list)
    evaluation = defaultdict(list)
    for row in rows:
        p = row.actual
        if row.group >= 0 and p.entry:
            if (
                p.exit <= p.entry
                or p.entry != row.stamp + 60
                or p.net is None
                or p.gross is None
            ):
                raise ValueError("invalid execution clock")
            known = p.exit + 60
            past[(known + MSK) // DAY, row.group].append(Sample(known, p.gross, p.net))
        if start <= row.stamp < end:
            evaluation[(row.stamp + MSK) // DAY].append(row)
    models = []
    decisions = []
    for t in range(start, end, DAY):
        d = (t + MSK) // DAY
        current = {}
        for g in range(8):
            history = [s for j in range(d - 28, d) for s in past[j, g]]
            f = stats(history, t)
            current[g] = f
            models.append({"day": t, "group": g, **asdict(f), "accepted": f.accepted})
        for row in evaluation[d]:
            row.forecast = current.get(row.group, Forecast(0, 0))
            decisions.append(row)
    return decisions, models


def summarize(census: np.ndarray, actors: list[dict], signals: list[Observation]):
    counts = Counter(r.stamp for r in signals)
    if sum(a["observations"] for a in actors) != counts.total():
        raise ArithmeticError("missing symbols")
    return {
        "markets": len(actors),
        "present": sum(a["available"] > 0 for a in actors),
        "comparable": sum(a["comparable"] > 0 for a in actors),
        "minutes": len(census),
        "bars": int(census[:, 0].sum()),
        "comparable_bars": int(census[:, 1].sum()),
        "median_markets": float(np.median(census[:, 1])),
        "max_markets": int(census[:, 1].max()),
        "above": int(census[:, 3].sum()),
        "crossings": int(census[:, 4].sum()),
        "observations": len(signals),
        "minutes_with_ideas": len(counts),
        "multi": sum(n >= 2 for n in counts.values()),
        "peak": max(counts.values(), default=0),
        "without_peers": sum(r.group < 0 for r in signals),
        "accepted": sum(
            r.forecast.accepted and r.actual.state != "boundary" for r in signals
        ),
    }
