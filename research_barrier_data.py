"""One dated cohort of closed 15-minute spot candles and local trading assumptions."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_spot_portfolio import MSK, Terms, midnight

BAR = 900
DAY = 96
HISTORY = 64 * DAY
WEEK = 7 * DAY
TICK = 24
FIELDS = ("open", "high", "low", "close", "volume", "quote")
O, H, L, C, V, Q = range(len(FIELDS))
BOUNDARIES = (
    "2019-01-07",
    "2020-01-06",
    "2021-01-04",
    "2022-01-03",
    "2023-01-02",
    "2024-01-01",
    "2024-12-30",
    "2025-12-29",
    "2026-12-14",
)
STAGES = {"development": (0, 1, 2, 3), "validation": (4, 5), "test": (6, 7)}


@dataclass(frozen=True)
class Series:
    first: int
    symbols: tuple[str, ...]
    x: np.ndarray
    terms: tuple[Terms | None, ...]
    max_quote: tuple[D, ...]

    def __post_init__(self):
        now = datetime.fromtimestamp(self.first, MSK)
        n = len(self.symbols)
        if (
            now.weekday() != 0
            or now.hour
            or now.minute
            or now.second
            or now.microsecond
            or len(self.terms) != n
            or len(self.max_quote) != n
            or not 4 <= n <= 20
            or len(set(self.symbols)) != n
            or self.symbols[:2] != ("BTC", "ETH")
            or any(not re.fullmatch("[A-Z0-9]{2,12}", s) for s in self.symbols)
            or self.x.ndim != 3
            or self.x.shape[1:] != (n, 6)
            or self.x.dtype != np.float64
            or len(self.x) <= HISTORY
            or (len(self.x) - HISTORY) % WEEK
        ):
            raise ValueError("Malformed calendar or instrument set")
        for i, (term, cap) in enumerate(zip(self.terms, self.max_quote, strict=True)):
            x = self.x[:, i]
            o, h, low, c, v, q = x.T
            if (
                not cap.is_finite()
                or cap < 0
                or (term is None) != (cap == 0)
                or (term is None and np.isfinite(x).any())
            ):
                raise ValueError("Unpriced instrument must have no tradable candles")
            tol = np.maximum(0.02, q * 2e-5)
            if (
                np.isinf(x).any()
                or np.any(np.isfinite(x[:, 1:]) != np.isfinite(c[:, None]))
                or np.any(np.isfinite(c) & ~np.isfinite(o))
                or np.any(o <= 0)
                or np.any(low <= 0)
                or np.any(h < np.maximum(o, c))
                or np.any(low > np.minimum(o, c))
                or np.any(v <= 0)
                or np.any(q <= 0)
                or np.any(q < v * low - tol)
                or np.any(q > v * h + tol)
            ):
                raise ValueError(f"Inconsistent candle for {self.symbols[i]}")
        self.x.flags.writeable = False

    @property
    def weeks(self) -> int:
        return (len(self.x) - HISTORY) // WEEK


def save(p: Series, f: Path) -> None:
    limits = []
    for t in p.terms:
        row = (
            ("",) * 5
            if t is None
            else tuple(str(z) for z in (t.tick, t.step, t.minimum, t.maximum, t.notional))
        )
        limits.append(row)
    np.savez_compressed(
        f,
        first=p.first,
        fields=FIELDS,
        names=p.symbols,
        limits=limits,
        cap=[str(x) for x in p.max_quote],
        prices=p.x,
    )


def load_file(f: Path) -> Series:
    with np.load(f, allow_pickle=False) as t:
        if (
            set(t.files) != {"first", "names", "prices", "cap", "limits", "fields"}
            or tuple(t["fields"]) != FIELDS
            or t["first"].shape
            or t["first"].dtype.kind != "i"
        ):
            raise ValueError("Invalid snapshot format")
        terms = tuple(None if not any(row) else Terms(*map(D, row)) for row in t["limits"].tolist())
        return Series(
            int(t["first"]), tuple(t["names"].tolist()), t["prices"], terms, tuple(map(D, t["cap"].tolist()))
        )


def snapshots(folder: Path, section: str) -> dict[str, str]:
    if section not in STAGES:
        raise ValueError("Unknown observation period")
    hashes = {}
    for i in STAGES[section]:
        f = folder / f"okx{i}.npz"
        with f.open("rb") as stream:
            hashes[f.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if json.loads(f.with_suffix(".json").read_bytes())["sha"] != hashes[f.name]:
            raise ValueError("Snapshot changed")
    return hashes


def load(folder: Path, section: str) -> list[Series]:
    snapshots(folder, section)
    result = []
    for i in STAGES[section]:
        p = load_file(folder / f"okx{i}.npz")
        if (
            p.first != midnight(BOUNDARIES[i])
            or p.first + p.weeks * WEEK * BAR != midnight(BOUNDARIES[i + 1])
            or len(p.symbols) != (18 if i == 0 else 20)
        ):
            raise ValueError("Mismatched date range")
        result.append(p)
    return result
