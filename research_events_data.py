"""Hourly observations since the first reported spot trade. No account or HTTP client."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from research_relay_study import write
from research_spot_portfolio import midnight

HOUR = 3600
DAY = 24 * HOUR
WEEK = 7 * DAY
LIMIT = 42
STAGES = {
    "development": (midnight("2019-01-07"), midnight("2023-01-02")),
    "validation": (midnight("2023-01-02"), midnight("2024-12-30")),
    "test": (midnight("2024-12-30"), midnight("2026-11-30")),
}
O, H, L, C, V, Q, BUY, COUNT, TURN, M0, M1, M5 = range(12)
FIELDS = (
    "opening",
    "high",
    "low",
    "close",
    "volume",
    "quote",
    "aggressive_buy",
    "prints",
    "first_minute_quote",
    "minute_0",
    "minute_1",
    "minute_5",
)
OBSERVATIONS = (2, 4, 8, 12)
HOLDS = (3, 6, 12, 24)
SEATS = (1, 2, 4)
MINIMUMS = (10000, 100000, 1000000)
FAMILIES = ("all", "pressure", "breakout", "reclaim", "absorption", "cooling", "rebound", "expansion")
GRACE = 2
LAG = 3


@dataclass(frozen=True)
class Launch:
    symbol: str
    first: int
    x: np.ndarray

    def __post_init__(self):
        if (
            not self.symbol.isalnum()
            or len(self.symbol) > 40
            or self.symbol.upper() != self.symbol
            or type(self.first) is not int
            or self.first % HOUR
            or self.x.shape != (LIMIT, len(FIELDS))
            or self.x.dtype != np.float64
            or np.isinf(self.x).any()
        ):
            raise ValueError("Invalid spot event or clock")
        o, h, low, c, v, q, buy, n, turn, m0, m1, m5 = self.x.T
        full = np.isfinite(c)
        if (
            not np.isfinite(o[0])
            or np.any(np.isfinite(self.x[:, 1:7]) != full[:, None])
            or np.any(full & np.isnan(o))
            or np.any(o <= 0)
            or np.any(low <= 0)
            or np.any(low > np.minimum(o, c))
            or np.any(h < np.maximum(o, c))
            or np.any(q <= 0)
            or np.any(v <= 0)
            or np.any(buy < 0)
            or np.any(buy > q + 0.0001)
            or np.any(q < low * v - np.maximum(0.02, q * 2e-5))
            or np.any(q > h * v + np.maximum(0.02, q * 2e-5))
            or np.any(turn < 0)
            or np.any(turn > q + 0.0001)
            or np.any(np.isfinite(self.x[:, 7:]) & ~full[:, None])
            or np.any(n <= 0)
            or np.any(n != np.floor(n), where=np.isfinite(n))
            or np.any((turn > 0) != np.isfinite(m0))
            or np.any(np.isfinite(n) != np.isfinite(turn))
        ):
            raise ValueError("Inconsistent quote, price or volume")
        for p in (m0, m1, m5):
            if np.any((p < low) | (p > h)) or np.any(np.isfinite(p) & ~np.isfinite(turn)):
                raise ValueError("Invalid minute price")
        self.x.flags.writeable = False


@dataclass(frozen=True)
class Rule:
    observe: int
    hold: int
    seats: int
    family: str
    strict: int
    minimum: int

    def __post_init__(self):
        if (
            any(type(x) is not int for x in (self.observe, self.hold, self.seats, self.strict, self.minimum))
            or self.observe not in OBSERVATIONS
            or self.hold not in HOLDS
            or self.seats not in SEATS
            or self.minimum not in MINIMUMS
            or self.family not in FAMILIES
            or self.strict not in (0, 1)
            or (self.family == "all" and self.strict)
        ):
            raise ValueError("Unregistered cohort rule")


def spec() -> Rule:
    """Reference timing and size with no directional filter."""
    return Rule(2, 3, 1, "all", 0, MINIMUMS[0])


def grid():
    for n, h, seats, m, kind in product(OBSERVATIONS, HOLDS, SEATS, MINIMUMS, FAMILIES):
        for strict in range(1 if kind == "all" else 2):
            yield Rule(n, h, seats, kind, strict, m)


def encode(rule: Rule) -> dict:
    return asdict(rule)


def decode(item: dict) -> Rule:
    return Rule(**item)


def eligible(event: Launch, rule: Rule) -> bool:
    """Every condition, including the volume threshold, uses closed bars only."""
    a = event.x[: rule.observe, :7]
    if not np.isfinite(a).all() or a[-1, Q] < rule.minimum:
        return False
    if rule.family == "all":
        return True
    last = a[-1]
    prior = a[:-1]
    c = last[C]
    mid = a[:, Q].sum() / a[:, V].sum()
    late = last[Q] / last[V]
    lift = c / a[-2, C] - 1.0
    flow = last[BUY] / last[Q]
    drift = flow - prior[:, BUY].sum() / prior[:, Q].sum()
    size = last[Q] / prior[:, Q].mean()
    top = prior[:, H].max()
    low = prior[:, L].min()
    k = rule.strict
    if rule.family == "pressure":
        return bool(flow >= 0.50 + 0.06 * k and c >= mid * (1 + 0.01 * k))
    if rule.family == "breakout":
        return bool(c >= top * (1 + 0.01 * k) and size >= 0.25 + 0.25 * k)
    if rule.family == "reclaim":
        return bool(a[-2, C] < mid and c > mid and drift >= 0.02 * k - 1e-14)
    if rule.family == "absorption":
        return bool(flow <= 0.48 - 0.04 * k and c > late and lift >= 0)
    if rule.family == "cooling":
        return bool(size <= 0.6 - 0.25 * k and c >= mid and c >= late and flow >= 0.45)
    if rule.family == "rebound":
        return bool(low <= top * (0.9 - 0.1 * k) and c >= low * 1.04 and lift >= 0.01 and drift > 0.0)
    return bool(size >= 1 + 0.5 * k and lift >= 0.02 + 0.03 * k and c >= late)


def checked(items: list[Launch], first: int, weeks: int):
    if (
        type(weeks) is not int
        or not 1 <= weeks <= 208
        or type(first) is not int
        or (first - STAGES["test"][0]) % WEEK
        or len({e.symbol for e in items}) != len(items)
        or any(not first <= e.first < first + weeks * WEEK for e in items)
    ):
        raise ValueError("Expected distinct symbols in full Monday weeks")


def plans(items: list[Launch], rule: Rule, first: int, weeks: int) -> list[list[Launch]]:
    checked(items, first, weeks)
    orders: list[list[Launch]] = [[] for _ in range(weeks)]
    for e in items:
        w = (e.first - first) // WEEK
        if e.first + (rule.observe + LAG + rule.hold + GRACE) * HOUR >= first + (w + 1) * WEEK:
            continue
        if eligible(e, rule):
            orders[w].append(e)
    for week in orders:
        week.sort(key=lambda e: (e.first, -e.x[rule.observe - 1, Q], e.symbol))
    return orders


def validate(items: list[Launch], stage: str, source: str, reference: str):
    if (
        stage not in STAGES
        or source not in ("bybit", "binance")
        or (source == "bybit" and stage != "test")
        or not re.fullmatch("[a-f0-9]{64}", reference)
    ):
        raise ValueError("Unexpected event data source")
    first, end = STAGES[stage]
    checked(items, first, (end - first) // WEEK)
    for e in items:
        if np.any(np.isfinite(e.x[(end - e.first) // HOUR :])):
            raise ValueError("Observation beyond sample end")


def save(path: Path, items: list[Launch], stage: str, source: str, reference: str):
    validate(items, stage, source, reference)
    values = [
        {
            "symbol": e.symbol,
            "first": e.first,
            "x": [[None if np.isnan(v) else v for v in row] for row in e.x.tolist()],
        }
        for e in items
    ]
    write(
        path, {"fields": FIELDS, "stage": stage, "source": source, "reference": reference, "events": values}
    )


def read(path: Path, stage: str, source: str) -> list[Launch]:
    obj = json.loads(path.read_bytes())
    if (obj["stage"], obj["source"], tuple(obj["fields"])) != (stage, source, FIELDS):
        raise ValueError("Different venue or event sample")
    result = [
        Launch(row["symbol"], row["first"], np.array(row["x"], dtype=np.float64)) for row in obj["events"]
    ]
    validate(result, stage, source, obj["reference"])
    return result
