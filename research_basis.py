"""Offline spot signal hypotheses with optional perpetual-market confirmation.

The perpetual contract is a source of public observations only. All candidate
prices, liquidity, risk and simulated positions refer to the spot instrument.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import median

INTERVAL = 900
LOOKBACK = 96
STRATEGIES = ("spot", "spot_confirmed", "basis_recovery")


@dataclass(frozen=True, slots=True)
class Bar:
    high: float
    low: float
    close: float
    turnover: float

    def __post_init__(self):
        if not (0 < self.low <= self.close <= self.high and math.isfinite(self.high)
                and self.turnover >= 0 and math.isfinite(self.turnover)):
            raise ValueError("Invalid price or quote turnover")


@dataclass(frozen=True, slots=True)
class Candidate:
    symbol: str
    known_at: int
    rank: float
    price: float
    stop: float
    tp1: float
    tp2: float
    basis_delta: float | None
    spot_multiple: float
    swap_multiple: float | None
    volume_usdt: float
    strategies: tuple[str, ...]


def signals(
    symbol: str, spot: Mapping[int, Bar], perpetual: Mapping[int, Bar] | None,
    btc: Mapping[int, Bar], *, as_of: int,
) -> Candidate | None:
    """Evaluate the last 24 complete hours of a matched spot and swaps panel.

    Pass None explicitly to study the full spot catalog without requiring
    a matching swap. A supplied incomplete swap history remains ineligible.
    """
    if as_of % INTERVAL or not symbol.endswith("/USDT"):
        raise ValueError("Expected a 15-minute boundary and USDT instrument")
    times = range(as_of - LOOKBACK * INTERVAL, as_of, INTERVAL)
    if any(t not in spot or t not in btc for t in times):
        return None
    if perpetual is not None and any(t not in perpetual for t in times):
        return None
    last = as_of - INTERVAL
    bar = spot[last]
    previous = spot[last - INTERVAL]
    if bar.turnover < 50_000 or bar.close <= previous.close:
        return None
    if any(min(spot[t].turnover, btc[t].turnover) <= 0 for t in times[-6:]):
        return None
    if perpetual is not None and any(perpetual[t].turnover <= 0 for t in times[-6:]):
        return None
    change = bar.close / spot[last - 4 * INTERVAL].close - 1
    relative = change - (btc[last].close / btc[last - 4 * INTERVAL].close - 1)
    momentum = change >= 0.014 and (symbol == "BTC/USDT" or relative > 0)
    fell = previous.close / spot[last - 5 * INTERVAL].close <= 0.98
    if not (momentum or (perpetual is not None and fell)):
        return None
    # Keep both the possible shock bar and the reaction out of the reference sample.
    history = times[:-2]
    spot_normal = median(spot[t].turnover for t in history)
    if spot_normal <= 0:
        return None
    spot_multiple = bar.turnover / spot_normal
    if spot_multiple < 1.5:
        return None
    delta = swap_multiple = None
    modes = ["spot"] if momentum else []
    if perpetual is not None:
        swap_normal = median(perpetual[t].turnover for t in history)
        if swap_normal <= 0:
            return None
        swap_multiple = perpetual[last].turnover / swap_normal
        normal = median(perpetual[t].close / spot[t].close for t in history)
        delta = perpetual[last].close / bar.close - normal
        prior = perpetual[last - INTERVAL].close / previous.close - normal
        if (momentum and perpetual[last].close > perpetual[last - INTERVAL].close
                and abs(delta) <= 0.001 and spot_multiple >= swap_multiple):
            modes.append("spot_confirmed")
        if fell and prior <= -0.002 and abs(delta) <= abs(prior) / 2 and bar.close >= previous.close * 1.005:
            modes.append("basis_recovery")
    if not modes:
        return None
    average_range = sum(max(spot[t].high, spot[t - INTERVAL].close)
                        - min(spot[t].low, spot[t - INTERVAL].close) for t in times[-14:]) / 14
    distance = max(0.016 * bar.close, 1.5 * average_range)
    if distance > 0.04 * bar.close:
        return None
    return Candidate(symbol, as_of, spot_multiple, bar.close, bar.close - distance,
                     bar.close + 1.5 * distance, bar.close + 3 * distance,
                     delta, spot_multiple, swap_multiple, bar.turnover, tuple(modes))
