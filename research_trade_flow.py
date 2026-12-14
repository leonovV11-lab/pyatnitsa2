"""Offline research on two consecutive, reconciled minutes of public spot trades."""

import math
from collections.abc import Mapping, Sequence
from typing import Literal

FlowDecision = Literal["buy_pressure", "no_buy_pressure", "unverified"]


def trade_flow_decision(
    minutes: Sequence[Mapping[str, object]], *, signal_time: int,
) -> FlowDecision:
    """Use only the two complete minutes immediately preceding the signal.

    Input rows are per symbol, in increasing timestamp order. The archive
    reader sets matched only after checking trade OHLCV against the venue.
    Unverified observations must be counted separately from failed signals.
    """
    if signal_time <= 0 or signal_time % 60 or len(minutes) != 2:
        return "unverified"
    both_positive = True
    for row, start in zip(minutes, (signal_time - 120, signal_time - 60), strict=True):
        if row.get("matched") is not True or row.get("stamp") != start:
            return "unverified"
        first, last, count = row.get("first_ms"), row.get("last_ms"), row.get("count")
        if not (type(first) is int and type(last) is int and type(count) is int and count > 0
                and start * 1000 <= first <= last < (start + 60) * 1000):
            return "unverified"
        buy, sell = row.get("buy_quote"), row.get("sell_quote")
        if not (isinstance(buy, (float, int)) and isinstance(sell, (float, int))
                and not isinstance(buy, bool) and not isinstance(sell, bool)
                and math.isfinite(buy) and math.isfinite(sell) and min(buy, sell) >= 0 and max(buy, sell) > 0):
            return "unverified"
        both_positive &= buy > sell
    return "buy_pressure" if both_positive else "no_buy_pressure"
