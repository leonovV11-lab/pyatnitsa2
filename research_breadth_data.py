"""Archived spot cohorts. Features from complete blocks, execution from individual hourly opens."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from research_spot_portfolio import MSK, midnight

HOUR = 3600
BAR = 6 * HOUR
DAY = 4
WEEK = 28
HISTORY = 40 * DAY
FIELDS = (
    "open_1",
    "open_2",
    "open_3",
    "open_4",
    "open_5",
    "high",
    "low",
    "close",
    "quote",
    "aggressive_buy_quote",
)
H, L, C, Q, BUY = range(5, 10)
DATES = (
    "2018-01-01",
    "2019-01-07",
    "2020-01-06",
    "2021-01-04",
    "2022-01-03",
    "2023-01-02",
    "2024-01-01",
    "2024-12-30",
    "2025-12-29",
    "2026-11-30",
)
STAGES = {"warm": (0,), "development": (1, 2, 3, 4), "validation": (5, 6), "test": (7, 8)}


def reserved(name: str) -> bool:
    if name in ("BTC", "ETH"):
        return False
    return int.from_bytes(hashlib.sha256((name + "USDT").encode()).digest()[:4], "big") % 5 == 0


def aggregate(hours: np.ndarray) -> np.ndarray:
    """Input O, H, L, C, quote, taker quote in chronological order. Six complete rows per signal."""
    if hours.ndim != 2 or hours.shape[1] != 6 or len(hours) % 6 or hours.dtype != np.float64:
        raise ValueError("Invalid hourly shape")
    view = hours.reshape(-1, 6, 6)
    result = np.full((len(view), len(FIELDS)), np.nan)
    result[:, :5] = view[:, 1:, 0]
    valid = np.isfinite(view).all(axis=(1, 2))
    clean = view[valid]
    result[valid, H] = clean[:, :, 1].max(axis=1)
    result[valid, L] = clean[:, :, 2].min(axis=1)
    result[valid, C] = clean[:, -1, 3]
    result[valid, Q:] = clean[:, :, 4:].sum(axis=1)
    return result


@dataclass(frozen=True)
class Frame:
    first: int
    names: tuple[str, ...]
    x: np.ndarray

    def __post_init__(self):
        now = datetime.fromtimestamp(self.first, MSK)
        n = len(self.names)
        if (
            now.weekday() != 0
            or now.hour
            or now.minute
            or now.second
            or now.microsecond
            or not 4 <= n <= 1200
            or self.names[:2] != ("BTC", "ETH")
            or len(set(self.names)) != n
            or any(not (s.isalnum() and len(s) <= 32 and s == s.upper()) for s in self.names)
            or self.x.ndim != 3
            or self.x.shape[1:] != (n, len(FIELDS))
            or self.x.dtype != np.float64
            or len(self.x) <= HISTORY
            or (len(self.x) - HISTORY) % WEEK
        ):
            raise ValueError("Invalid clock, assets or matrix")
        for a in range(0, n, 32):
            data = self.x[:, a : a + 32]
            valid = np.isfinite(data[:, :, C])
            row = data[valid]
            if (
                np.isinf(data).any()
                or np.any(data[:, :, :5] <= 0)
                or np.any(np.isfinite(data[:, :, H:]) != valid[:, :, None])
                or not np.isfinite(row).all()
                or np.any(row[:, H] < np.maximum(row[:, C], row[:, :5].max(axis=1)))
                or np.any(row[:, L] > np.minimum(row[:, C], row[:, :5].min(axis=1)))
                or np.any(row[:, L] <= 0)
                or np.any(row[:, Q] <= 0)
                or np.any(row[:, BUY] < 0)
                or np.any(row[:, BUY] > row[:, Q])
            ):
                raise ValueError("Inconsistent spot observations")
        self.x.flags.writeable = False

    @property
    def weeks(self) -> int:
        return (len(self.x) - HISTORY) // WEEK


def save(frame: Frame, file: Path) -> None:
    np.savez_compressed(file, first=frame.first, fields=FIELDS, names=frame.names, prices=frame.x)


def read(file: Path) -> Frame:
    with np.load(file, allow_pickle=False) as t:
        if (
            set(t.files) != {"first", "names", "prices", "fields"}
            or tuple(t["fields"]) != FIELDS
            or t["first"].shape
            or t["first"].dtype.kind != "i"
        ):
            raise ValueError("Invalid archive")
        return Frame(int(t["first"]), tuple(t["names"].tolist()), t["prices"])


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root: Path, period: str) -> dict:
    result = {}
    if period not in STAGES:
        raise ValueError("Invalid period")
    for idx in STAGES[period]:
        f = root / f"history{idx}.npz"
        value = digest(f)
        if value != json.loads(f.with_suffix(".json").read_bytes())["sha"]:
            raise ValueError("Snapshot changed")
        result[f.name] = value
    return result


def load(root: Path, idx: int) -> Frame:
    if not 0 <= idx < len(DATES) - 1:
        raise ValueError("Unknown observation period")
    f = root / f"history{idx}.npz"
    if digest(f) != json.loads(f.with_suffix(".json").read_bytes())["sha"]:
        raise ValueError("Changed snapshot")
    p = read(f)
    if p.first != midnight(DATES[idx]) or p.first + p.weeks * WEEK * BAR != midnight(DATES[idx + 1]):
        raise ValueError("Unexpected history range")
    return p
