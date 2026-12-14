"""Cross-sectional spot momentum hypothesis for historical comparisons only."""

import math
from collections.abc import Mapping

Bar = tuple[float, float, float, float, float]
BAR_SECONDS = 300
LOOKBACK_BARS = 48
BENCHMARK = "BTC/USDT"


def rotation_candidate(
    prices: Mapping[str, Mapping[int, Bar]], *, as_of: int, round_trip_cost: float,
) -> tuple[dict | None, str]:
    """Consider one leader per half-hour, using a fixed panel of closed 5m bars.

    Prices are keyed by bar opening time in Unix seconds. Each bar contains
    open, high, low, close and base volume. Input must be an aligned panel
    of validated, same-venue USDT spot instruments fixed before the test.
    """
    if as_of % 1800 or not math.isfinite(round_trip_cost) or not 0 < round_trip_cost < 1:
        return None, "invalid_request"
    if BENCHMARK not in prices or len(prices) < 3:
        return None, "missing_panel"
    clocks = range(as_of - LOOKBACK_BARS * BAR_SECONDS, as_of, BAR_SECONDS)
    history = {}
    returns = {}
    for symbol, series in prices.items():
        if not symbol.endswith("/USDT") or any(t not in series for t in clocks):
            return None, "missing_panel"
        rows = [series[t] for t in clocks]
        if any(not (0 < lo <= min(o, c) <= max(o, c) <= h and v >= 0
                    and math.isfinite(h) and math.isfinite(v)) for o, h, lo, c, v in rows):
            return None, "invalid_bar"
        returns[symbol] = rows[-1][3] / rows[-13][3] - 1
        history[symbol] = rows

    rising = sum(x > 0 for x in returns.values())
    if returns[BENCHMARK] <= 0 or 3 * rising < 2 * len(returns):
        return None, "weak_breadth"
    symbol = min(returns, key=lambda pair: (-returns[pair], pair))
    if returns[symbol] <= returns[BENCHMARK] or returns[symbol] < 2 * round_trip_cost:
        return None, "insufficient_momentum"
    bars = history[symbol]
    recent_volume = sum(row[4] for row in bars[-3:])
    usual_volume = sum(row[4] for row in bars[-15:-3]) / 4
    if usual_volume <= 0 or recent_volume < 1.5 * usual_volume:
        return None, "no_volume_expansion"
    close = bars[-1][3]
    if close <= bars[-4][3]:
        return None, "fading_leader"
    ranges = [max(h, prev[3]) - min(lo, prev[3])
              for prev, (_, h, lo, _, _) in zip(bars[-15:-1], bars[-14:], strict=True)]
    atr = sum(ranges) / len(ranges)
    support = min(row[2] for row in bars[-3:])
    stop = support - atr / 4
    high = max(row[1] for row in bars)
    width = high - min(row[2] for row in bars)
    if not (atr > 0 and width > 0 and 0 < stop < support < close):
        return None, "invalid_levels"
    return {
        "strategy": "rotation_v1", "pattern": "breadth", "symbol": symbol,
        "snapshot_5m_close": as_of, "reference": close, "atr": atr,
        "confirmation_level": support, "stop": stop, "tp1": high + width / 2, "tp2": high + width,
        "score": 100 * (returns[symbol] - returns[BENCHMARK]),
        "rising": rising, "universe_size": len(prices), "volume_multiple": recent_volume / usual_volume,
    }, ""
