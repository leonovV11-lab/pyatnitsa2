"""Input boundary for offline hourly spot experiments. No credentials or exchange clients."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

import numpy as np

from research_spot_portfolio import MSK, Terms

HOUR = 3600
WEEK = 168
HISTORY = 64 * 24
FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote",
    "taker_buy_quote",
    "krw_close",
    "krw_units",
    "usd_close",
    "usd_units",
)
OPEN, HIGH, LOW, C, V, Q, BUY, KC, KV, UC, UV = range(len(FIELDS))


@dataclass(frozen=True)
class Panel:
    """One historical cohort. Row HISTORY opens at the first decision of the period."""

    first: int
    symbols: tuple[str, ...]
    x: np.ndarray
    terms: tuple[Terms, ...]

    def __post_init__(self):
        now = datetime.fromtimestamp(self.first, MSK)
        n = len(self.symbols)
        if (
            now.weekday()
            or now.hour
            or now.minute
            or now.second
            or now.microsecond
            or not 4 <= n <= 254
            or self.symbols[:2] != ("BTC", "ETH")
            or len(set(self.symbols)) != n
            or len(self.terms) != n
            or not all(re.fullmatch(r"[A-Z0-9]{2,12}", s) for s in self.symbols)
        ):
            raise ValueError("Invalid clock or spot instrument list")
        if (
            self.x.ndim != 3
            or self.x.shape[1:] != (n, len(FIELDS))
            or self.x.dtype != np.float64
            or len(self.x) <= HISTORY
            or (len(self.x) - HISTORY) % WEEK
            or np.isinf(self.x).any()
        ):
            raise ValueError("Need whole weeks, hourly history and the expected columns")
        op, high, low, c, base, quote, buy, kc, kv, uc, uv = np.moveaxis(self.x, 2, 0)
        if (
            np.any(np.isfinite(self.x[:, :, 1:7]) != np.isfinite(c)[:, :, None])
            or np.any(op <= 0)
            or np.any(np.isfinite(c) & ~np.isfinite(op))
            or np.any(low <= 0)
            or np.any(low > np.minimum(op, c))
            or np.any(high < np.maximum(op, c))
            or np.any(quote <= 0)
            or np.any(base <= 0)
            or np.any(buy < 0)
            or np.any(buy > quote + 0.01)
            or np.any(quote < low * base - np.maximum(0.01, 1e-6 * quote))
            or np.any(quote > high * base + np.maximum(0.01, 1e-6 * quote))
        ):
            raise ValueError("Invalid execution prices or turnover")
        for price, units in ((kc, kv), (uc, uv)):
            if np.any(np.isfinite(price) != np.isfinite(units)) or np.any(price <= 0) or np.any(units <= 0):
                raise ValueError("Inconsistent external price and quantity")
        for term in self.terms:
            if not isinstance(term, Terms):
                raise TypeError("Expected trading terms")
        self.x.flags.writeable = False

    @property
    def weeks(self) -> int:
        return (len(self.x) - HISTORY) // WEEK


def save(panel: Panel, path: Path) -> None:
    terms = [[str(z) for z in (t.tick, t.step, t.minimum, t.maximum, t.notional)] for t in panel.terms]
    np.savez_compressed(path, first=panel.first, fields=FIELDS, symbols=panel.symbols, terms=terms, x=panel.x)


def read(path: Path) -> Panel:
    with np.load(path, allow_pickle=False) as f:
        names = {"first", "fields", "symbols", "terms", "x"}
        if (
            set(f.files) != names
            or tuple(f["fields"]) != FIELDS
            or f["first"].shape
            or f["first"].dtype.kind != "i"
        ):
            raise ValueError("Different hourly data format")
        terms = tuple(Terms(*map(Decimal, row)) for row in f["terms"].tolist())
        return Panel(int(f["first"]), tuple(f["symbols"].tolist()), f["x"], terms)


def consecutive(panels: list[Panel]) -> None:
    if not panels or any(
        b.first != a.first + a.weeks * WEEK * HOUR or len(b.symbols) != len(a.symbols)
        for a, b in pairwise(panels)
    ):
        raise ValueError("Unaligned annual snapshots")
