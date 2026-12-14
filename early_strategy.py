"""Pre-breakout spot hypotheses. No execution, network, order or message APIs."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, median

STEP = 900
HISTORY = 32
STRATEGY = "early_pressure_v2"


@dataclass(frozen=True, slots=True)
class Candle:
    start: int
    high: float
    low: float
    close: float
    turnover: float

    def __post_init__(self):
        if (self.start <= 0 or self.start % STEP or not 0 < self.low <= self.close <= self.high < math.inf
                or not 0 <= self.turnover < math.inf):
            raise ValueError("Invalid closed 15m candle")


@dataclass(frozen=True, slots=True)
class Idea:
    symbol: str
    known_at: int
    price: float
    stop: float
    tp1: float
    tp2: float
    volume_usdt: float
    rank: float
    regime: str
    volume_ratio: float
    hourly_change: float
    compression: float
    pressure: float


def early_candidate(symbol: str, bars: Sequence[Candle], btc: Sequence[Candle], *, as_of: int) -> Idea | None:
    """Use exactly 32 consecutive completed candles, oldest first, with no forming bar."""
    if (as_of % STEP or not symbol.endswith("/USDT") or len(bars) != HISTORY or len(btc) != HISTORY
            or bars[-1].turnover < 50_000):
        return None
    for i, (bar, benchmark) in enumerate(zip(bars, btc, strict=True)):
        if bar.start != benchmark.start or bar.start != as_of - (HISTORY - i) * STEP:
            return None
    if any(min(a.turnover, b.turnover) <= 0 for a, b in zip(bars[-6:], btc[-6:], strict=True)):
        return None
    last = bars[-1]
    price = last.close
    change = price / bars[-5].close - 1
    # Do not chase the previous model's 1.4% hourly breakout.
    if not (-0.006 <= change <= 0.008 and 1 <= price / bars[-2].close <= 1.006):
        return None
    btc_hour = btc[-1].close / btc[-5].close - 1
    btc_four = btc[-1].close / btc[-17].close - 1
    if btc_hour <= -0.01 or btc_four <= -0.02:
        return None
    regime = "trend" if btc_four >= 0.005 and btc_hour >= 0 else "range"
    reference = bars[:-4]
    normal = median(x.turnover for x in reference)
    normal_range = median(x.high - x.low for x in reference)
    if min(normal_range, normal) <= 0:
        return None
    ratio = last.turnover / normal
    compression = fmean(x.high - x.low for x in bars[-4:-1]) / normal_range
    if ratio < (1.5 if regime == "trend" else 2.0) or compression > 1.1:
        return None
    # Location of closes in their ranges, volume weighted. This is a proxy,
    # not an identification of trades, buyers, or individual accounts.
    def location(x: Candle) -> float:
        return (2 * x.close - x.low - x.high) / (x.high - x.low) if x.high > x.low else 0.0
    pressure = sum(location(x) * x.turnover for x in bars[-4:]) / sum(x.turnover for x in bars[-4:])
    if pressure < 0.20 or location(last) < 0.25:
        return None
    high = max(x.high for x in bars[-9:-1])
    if not 0.985 <= price / high <= 1.001:
        return None
    atr = fmean(max(x.high, prev.close) - min(x.low, prev.close)
                for x, prev in zip(bars[-14:], bars[-15:-1], strict=True))
    distance = max(0.016 * price, 1.5 * atr)
    if distance > 0.04 * price:
        return None
    score = math.log1p(min(ratio, 12)) + pressure - 0.5 * compression
    return Idea(symbol, as_of, price, price - distance, price + 1.5 * distance, price + 3 * distance,
                last.turnover, score, regime, ratio, change, compression, pressure)


def history_gate(net_returns: Sequence[tuple[int, float]], *, as_of: int) -> str:
    """Only matured simulated net returns. A negative edge suspends selection, not observation."""
    samples = [(ts, value) for ts, value in net_returns
               if as_of - 30 * 86400 <= ts < as_of and math.isfinite(value)]
    days = {ts // 86400 for ts, _ in samples}
    if len(samples) < 30 or len(days) < 5:
        return "insufficient"
    # Weight each UTC day equally to avoid overvaluing a single burst of correlated signals.
    daily = [fmean(v for t, v in samples if t // 86400 == day) for day in sorted(days)]
    mean = fmean(daily)
    if mean <= 0:
        return "suspended"
    se = math.sqrt(sum((v - mean) ** 2 for v in daily) / (len(daily) * (len(daily) - 1)))
    return "positive_sample" if mean > 2 * se else "uncertain"
