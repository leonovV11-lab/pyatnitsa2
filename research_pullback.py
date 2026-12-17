"""Offline hypotheses for spot leaders after a retracement. No order or Telegram interfaces."""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import correlation, fmean, median

HOUR = 3600
LOOKBACK = 48
EXCLUDE = frozenset(["BRL1", "PYUSD", "USAT", "USD1", "USDC", "USDG", "USDE", "USDS", "DAI", "FDUSD", "USDP", "TUSD"])
BTC = "BTC/USDT"


@dataclass(frozen=True, slots=True)
class Hour:
    start: int
    open: float
    high: float
    low: float
    close: float
    base_volume: float
    turnover: float

    def __post_init__(self):
        if (self.start <= 0 or self.start % HOUR or not self.low <= self.close <= self.high
                or not 0 < self.low <= self.open <= self.high < math.inf
                or not 0 <= self.base_volume < math.inf or not 0 <= self.turnover < math.inf):
            raise ValueError("Invalid hourly candle")


@dataclass(frozen=True, slots=True)
class Setup:
    symbol: str
    time: int
    reference: float
    stop: float
    target: float
    strength: float
    depth_atr: float
    turnover: float
    recovered: bool
    returns: tuple[float, ...]


def multiple(entry_cost: float, stop_net: float, target_net: float) -> float:
    if not 0 < stop_net < entry_cost < target_net < math.inf:
        return 0.0
    return (target_net - entry_cost) / (entry_cost - stop_net)


def correlated(a: Setup, b: Setup) -> bool:
    # Only use returns observable at the earlier decision for concurrent positions.
    left, right = sorted((a, b), key=lambda x: x.time)
    delta = (right.time - left.time) // HOUR
    n = min(len(left.returns), len(right.returns) - delta)
    if n < 24:
        return True
    x = left.returns[-n:]
    y = right.returns[-n - delta:len(right.returns) - delta]
    return len(set(x)) < 2 or len(set(y)) < 2 or correlation(x, y) >= 0.75


def _liquid(window: Mapping[str, Sequence[Hour]], now: int) -> dict[str, float]:
    """Accept an aligned, trailing panel with no forming or future candles."""
    if now % HOUR:
        raise ValueError("Require a whole-hour boundary")
    liquid = {}
    for symbol, bars in window.items():
        if not symbol.endswith("/USDT") or symbol.split("/")[0] in EXCLUDE:
            continue
        if len(bars) != LOOKBACK or any(b.start != now - (LOOKBACK - i) * HOUR for i, b in enumerate(bars)):
            raise ValueError("Incomplete or misaligned history")
        day = sum(b.turnover for b in bars[-24:])
        if day >= 2_000_000 and bars[-1].turnover >= 50_000 and all(b.turnover > 0 for b in bars[-24:]):
            liquid[symbol] = day
    return liquid


def scan(window: Mapping[str, Sequence[Hour]], *, now: int) -> tuple[list[Setup], Counter]:
    """Find relative leaders in a rising market, with or without a recovery close."""
    liquid = _liquid(window, now)
    stats = Counter()
    if BTC not in liquid or len(liquid) < 15:
        stats["thin_market"] += 1
        return [], stats
    focus = sorted(liquid, key=lambda s: (-liquid[s], s))[:40]
    btc = window[BTC]
    rising = sum(window[s][-1].close > window[s][-5].close for s in focus)
    if rising * 2 < len(focus) or btc[-1].close < 0.98 * btc[-7].close:
        stats["weak_market"] += 1
        return [], stats
    bench = btc[-7].close / btc[-43].close
    ideas = []
    for s in focus:
        if s == BTC:
            continue
        bars = window[s]
        recent = bars[-1]
        trend = bars[-7].close / bars[-43].close
        strength = trend - bench
        if strength < 0.02 or trend <= 1:
            stats["weak_leader"] += 1
            continue
        atr = fmean(max(b.high, p.close) - min(b.low, p.close)
                    for b, p in zip(bars[-24:], bars[-25:-1], strict=True))
        peak = max(b.high for b in bars[-13:-1])
        price = recent.close
        if atr <= 0 or not 1 <= (peak - price) / atr <= 4:
            stats["outside_retracement"] += 1
            continue
        stop = min(b.low for b in bars[-3:]) - 0.2 * atr
        # Both entry and exit cost 0.35% before tick rounding. Re-evaluate at fill.
        if multiple(price * 1.0035, stop * 0.9965, peak * 0.9965) < 1.25:
            stats["insufficient_room"] += 1
            continue
        recovered = recent.close > max(recent.open, bars[-2].close, (recent.high + recent.low) / 2)
        stats["recovery" if recovered else "waiting"] += 1
        returns = tuple(b.close / p.close - 1 for b, p in zip(bars[1:], bars[:-1], strict=True))
        ideas.append(Setup(s, now, price, stop, peak, strength, (peak - price) / atr,
                           recent.turnover, recovered, returns))
    return sorted(ideas, key=lambda x: (-x.strength, x.symbol)), stats


def reclaim(window: Mapping[str, Sequence[Hour]], *, now: int) -> tuple[list[Setup], Counter]:
    """Test failed breakdowns on unusual turnover, independent of leader ranking."""
    liquid = _liquid(window, now)
    stats = Counter()
    if BTC not in liquid or len(liquid) < 15:
        stats["thin_market"] += 1
        return [], stats
    btc = window[BTC]
    if btc[-1].close < 0.98 * btc[-2].close:
        stats["market_shock"] += 1
        return [], stats
    ideas = []
    for symbol in sorted(liquid, key=lambda s: (-liquid[s], s))[:40]:
        bars = window[symbol]
        latest = bars[-1]
        prior = bars[-25:-1]
        floor = min(row.low for row in prior[-12:])
        if not latest.low < floor < latest.close or latest.close <= (latest.high + latest.low) / 2:
            stats["no_reclaim"] += 1
            continue
        normal = median(row.turnover for row in prior)
        if normal <= 0 or latest.turnover < 1.5 * normal:
            stats["normal_turnover"] += 1
            continue
        atr = fmean(max(b.high, p.close) - min(b.low, p.close)
                    for b, p in zip(prior, bars[-26:-2], strict=True))
        target = max(row.high for row in prior)
        stop = latest.low - 0.2 * atr
        if atr <= 0 or multiple(latest.close * 1.0035, stop * 0.9965, target * 0.9965) < 1.25:
            stats["insufficient_room"] += 1
            continue
        volume_ratio = latest.turnover / normal
        strength = volume_ratio * (latest.close - latest.low) / (latest.high - latest.low)
        returns = tuple(b.close / p.close - 1 for b, p in zip(bars[1:], bars[:-1], strict=True))
        ideas.append(Setup(symbol, now, latest.close, stop, target, strength, (floor - latest.low) / atr,
                           latest.turnover, True, returns))
        stats["reclaimed"] += 1
    return sorted(ideas, key=lambda x: (-x.strength, x.symbol)), stats
