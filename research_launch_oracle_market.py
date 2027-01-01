"""Execution limits for V36. These arrays intentionally see the whole day.

Never import this module into the forecast, signal or trading pathways.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_lag_features import masks
from research_launch_universe_features import DAY, HOUR

MODES = ("open", "liquid", "hour", "alerts")
ENTRY = 1.0015
EXIT = 0.9985 * 0.998
TAKE = 0.998


@dataclass(frozen=True)
class Market:
    price: np.ndarray
    acquired: np.ndarray
    sale: np.ndarray
    sold: np.ndarray
    all_pairs: np.ndarray
    liquid: np.ndarray
    alerts: np.ndarray

    def buys(self, mode):
        require(mode in MODES, "unknown domain")
        if mode == "open":
            return self.all_pairs
        return self.alerts if mode == "alerts" else self.liquid


def levels(q):
    """1% of the smaller of the last hour and the sixth smallest hour."""
    require(q.ndim == 2 and q.shape[0] == 2 * DAY, "wrong history")
    valid = np.where(np.isfinite(q), q, 0.0)
    length = 2 * DAY - HOUR
    hours = np.zeros((length, valid.shape[1]))
    for j in range(HOUR):
        hours += valid[j : j + length]
    trailing = np.stack([hours[j : j + DAY] for j in range(0, DAY, HOUR)], axis=-1)
    trailing.partition(5, axis=-1)
    return 0.01 * np.minimum(hours[-DAY:], trailing[:, :, 5])


def build(x, signals):
    require(
        x.ndim == 3 and x.shape[0] == 2 * DAY and x.shape[2] == 6, "invalid horizon"
    )
    z = x[DAY:]
    o, c, base, quote = (z[:, :, k] for k in (0, 3, 4, 5))
    live = (base > 0) & (quote > 0) & (o > 0) & (c > 0)
    avg = np.divide(quote, base, out=np.zeros_like(base), where=live)
    # A decision at t can reserve money now, settle in candle t+1,
    # request an exit at t+2 and collect proceeds no earlier than t+4.
    price = np.zeros_like(base)
    price[:-1] = np.where(live[1:], np.maximum(o[1:], avg[1:]) * ENTRY, 0.0)
    price[-3:] = 0.0
    acquired = np.divide(TAKE, price, out=np.zeros_like(base), where=price > 0)
    sale = EXIT * avg
    sold = np.where(live, 0.01 * base, 0.0)
    all_pairs = np.zeros_like(base)
    all_pairs[:-1] = sold[1:] * price[:-1]
    all_pairs[all_pairs < 10 - 1e-8] = 0.0
    prior = x[DAY - 1 : 2 * DAY - 1, :, 3]
    eligible = masks(x)
    eligible[22 * HOUR + 1 :] = False
    # Deliberately round eligibility outward for the bound. A path must
    # pass a separate check using the exact guard and Decimal arithmetic.
    eligible &= (
        live
        & (np.abs(c / prior - 1) <= 0.005 + 1e-12)
        & (price <= prior * (1.005 + 1e-12))
    )
    liquid = np.where(eligible, np.minimum(all_pairs, levels(x[:, :, 5])), 0.0)
    liquid[liquid < 10 - 1e-8] = 0.0
    alerts = np.zeros_like(base)
    ids = set()
    for t, i in signals:
        require(
            0 <= t <= 22 * HOUR and 0 <= i < x.shape[1] and (t, i) not in ids,
            "invalid alert",
        )
        ids.add((t, i))
        alerts[t, i] = liquid[t, i]
    require(
        np.isfinite(acquired).all()
        and np.isfinite(sale).all()
        and np.isfinite(all_pairs).all(),
        "bad prices",
    )
    return Market(price, acquired, sale, sold, all_pairs, liquid, alerts)


def delay(mode):
    require(mode in MODES, "unknown domain")
    return HOUR + 1 if mode == "hour" else 3
