"""Point-in-time hourly signals for offline spot research. Timestamps are UTC seconds."""
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from research_pullback import BTC, HOUR

WEEK_HOURS = 168
FOUR = 4 * HOUR


@dataclass(frozen=True)
class Conditions:
    oi_change: float | None = None
    long_sales: float | None = None
    short_buys: float | None = None
    surprise: float | None = None

    @property
    def liquidations(self) -> bool:
        return self.long_sales is not None and self.short_buys is not None


@dataclass(frozen=True)
class Signal:
    symbol: str
    time: int
    price: float
    score: float
    risk: float
    accumulation: bool
    burst: bool
    favorable: bool = False
    retest: bool = False
    active: bool = False


def _index(rows: Sequence[Sequence[float]], width: int) -> dict[int, tuple[float, ...]]:
    result = {}
    for row in rows:
        t, *numbers = row
        if (len(numbers) != width or t <= 0 or t % FOUR or t in result
                or any(not isfinite(x) or x < 0 for x in numbers)):
            raise ValueError("Invalid or duplicate four-hour observation")
        result[int(t)] = tuple(numbers)
    return result


class Drivers:
    """No filling of missing intervals. Reports must have an earlier forecast."""
    def __init__(self, interest: Sequence[Sequence[float]], liquidations: Sequence[Sequence[float]],
                 events: Sequence[dict]) -> None:
        self.oi = _index(interest, 1)
        if any(value[0] <= 0 for value in self.oi.values()):
            raise ValueError("Nonpositive open interest")
        self.forced = _index(liquidations, 2)
        announcements = {}
        for event in events:
            at = event["time"]
            name = event["kind"]
            scale, unit = {"cpi_mom": (0.1, "pct"), "fed_change": (25, "bps"),
                           "nfp_change": (100, "thousand_jobs")}[name]
            if (not 0 < event["forecast_time"] < at or event["unit"] != unit
                    or at in announcements or not event.get("url") or not event.get("forecast_url")):
                raise ValueError("Missing or late consensus, conflicting report or invalid units")
            shock = (event["actual"] - event["expected"]) / scale
            if not isfinite(shock):
                raise ValueError("Unknown surprise")
            announcements[at] = round(shock, 8)
        self.news = sorted(announcements)
        self.surprises = announcements

    def at(self, now: int) -> Conditions:
        # A full hour is reserved for publication after a complete bucket or release.
        cutoff = now - HOUR
        t = cutoff // FOUR * FOUR
        prior = t - 24 * HOUR
        change = self.oi[t][0] / self.oi[prior][0] - 1 if t in self.oi and prior in self.oi else None
        sales, buys = self.forced.get(t, (None, None))
        pos = bisect_right(self.news, cutoff) - 1
        shock = None
        if pos >= 0 and cutoff - self.news[pos] < 24 * HOUR:
            shock = self.surprises[self.news[pos]]
        return Conditions(change, sales, buys, shock)


def validate(panel: Mapping[str, np.ndarray], start: int, end: int) -> None:
    if BTC not in panel or len(panel) < 2 or end <= start or start % HOUR or end % HOUR:
        raise ValueError("Missing BTC, other symbols or valid bounds")
    expected = np.arange(start, end, HOUR)
    for symbol, bars in panel.items():
        if (not symbol.endswith("/USDT") or bars.shape != (len(expected), 8)
                or not np.isfinite(bars).all() or not np.array_equal(bars[:, 0], expected)):
            raise ValueError("Missing or misaligned hours")
        _, o, h, low, c, base, quote, buys = bars.T
        tol = np.maximum(0.01, quote * 1e-8)
        if (np.any(low <= 0) or np.any(low > np.minimum(o, c)) or np.any(h < np.maximum(o, c))
                or np.any(base < 0) or np.any(buys < 0) or np.any(buys > quote)
                or np.any(quote < low * base - tol) or np.any(quote > h * base + tol)):
            raise ValueError("Invalid bar or taker turnover")


def screens(panel: Mapping[str, np.ndarray], *, retests: bool = False) -> dict[int, list[Signal]]:
    """An observation on bar j can only issue a signal at the start of j+1."""
    signals: dict[int, list[Signal]] = {}
    benchmark = pd.Series(panel[BTC][:, 4])
    week_open = pd.Series(panel[BTC][:, 1]).shift(WEEK_HOURS - 1)
    closes = pd.DataFrame({s: rows[:, 4] for s, rows in panel.items() if s != BTC})
    breadth = (closes > closes.shift(24)).mean(axis=1)
    favorable = (breadth >= .60) & (benchmark > benchmark.shift(72))
    for symbol, bars in panel.items():
        if symbol == BTC:
            continue
        _, _, high, low, close, _, quote, buys = (pd.Series(col) for col in bars.T)
        prev = close.shift()
        tr = pd.concat([high-low, (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
        atr = pd.Series(tr.rolling(24).mean() / close)
        floor = low.rolling(12).min()
        ceiling = high.rolling(12).max()
        flow = 2 * buys.rolling(12).sum() / quote.rolling(12).sum() - 1
        activity = quote.rolling(12).mean() / quote.shift(12).rolling(72).mean()
        # A proxy for buying pressure in a tight range, not an observed wallet balance.
        base = ((ceiling / floor - 1 < 5 * atr) & (flow > 0.02) & (activity >= 0.8)
                & (close >= (ceiling + floor) / 2) & (close / close.shift(12) < 1.03))
        armed = base.shift(1).rolling(8).max() == 1
        relative = close / close.shift(24) - benchmark / benchmark.shift(24)
        multiple = quote / quote.shift(1).rolling(24).mean()
        eligible = ((quote.rolling(168).sum() >= 14e6) & (quote.rolling(24).min() > 0)
                    & (close > ceiling.shift()) & (relative > 0)
                    & (close / close.shift(24) < 1.10) & (close / prev < 1.04)
                    & (multiple > 1.2) & (buys > 0.50 * quote) & (atr > 0))
        burst = (multiple >= 2.5) & (buys > .56 * quote) & (close > high.shift().rolling(48).max())
        strength = pd.Series(relative / atr + multiple.clip(upper=5) + 10*flow)
        # A recent range that exceeds twice the approximate stressed round-trip cost.
        active = ((high.rolling(24).max() / low.rolling(24).min() > 1.028)
                  & (benchmark > week_open))
        # A second entry hypothesis waits for a successful retest of a prior
        # consolidation breakout. A new breakout cannot confirm itself.
        if retests:
            level = ceiling.shift().where(eligible & armed).ffill(limit=7).shift()
            eligible = ((low <= level * 1.005) & (close >= level) & (close < level * 1.015)
                        & (close > prev) & (buys > .52 * quote) & (atr > 0)
                        & (quote.rolling(168).sum() >= 14e6) & (quote.rolling(24).min() > 0))
        for i in np.flatnonzero(np.asarray(eligible)):
            t = int(bars[i, 0]) + HOUR
            idea = Signal(symbol, t, float(close.iat[i]), float(strength.iat[i]),
                          min(.08, max(.03, 4 * float(atr.iat[i]))), retests or bool(armed.iat[i]),
                          bool(burst.iat[i]), bool(favorable.iat[i]), retests, bool(active.iat[i]))
            signals.setdefault(t, []).append(idea)
    for items in signals.values():
        items.sort(key=lambda s: (-s.score, s.symbol))
    return signals
