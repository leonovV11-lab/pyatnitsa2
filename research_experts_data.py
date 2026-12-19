"""UTC+3 daily panels for portfolio experts. Fill timestamps and end marks remain distinct."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_relay_study import digest, write
from research_spot_portfolio import midnight

DAY = 86400
WARM = 112
HIGH, LOW, CLOSE, Q, MARK, INTRADAY = range(3, 9)
PERIODS = {
    "test": ("kucoin", midnight("2024-01-01"), midnight("2026-12-14"), 38),
    "mirror": ("binance", midnight("2024-01-01"), midnight("2026-11-30"), 38),
    "wide": ("binance", midnight("2024-01-01"), midnight("2026-11-30"), 708),
    "earlier": ("binance", midnight("2019-01-07"), midnight("2024-01-01"), 708),
}


def fold(blocks: np.ndarray) -> np.ndarray:
    if (
        blocks.ndim != 3
        or blocks.shape[2] != 10
        or len(blocks) % 4
        or blocks.dtype != np.float64
    ):
        raise ValueError("Expected complete grid of six-hour blocks")
    x = blocks.reshape(len(blocks) // 4, 4, blocks.shape[1], 10)
    y = np.full((len(x), x.shape[2], 9), np.nan)
    y[:, :, :3] = x[:, 0, :, :5:2]
    complete = np.isfinite(x[:, :, :, 5:9]).all(axis=(1, 3))
    y[:, :, HIGH] = x[:, :, :, 5].max(1)
    y[:, :, LOW] = x[:, :, :, 6].min(1)
    y[:, :, Q] = x[:, :, :, 8].sum(1)
    y[:, :, CLOSE] = x[:, -1, :, 7]
    y[:, :, 3:7][~complete] = np.nan
    y[:, :, MARK] = x[:, -1, :, 7]
    incomplete = ~np.isfinite(y[:, :, MARK])
    for block in range(4):
        for field in (0, 1, 2, 3, 4, 7):
            item = x[:, block, :, field]
            np.copyto(y[:, :, INTRADAY], item, where=incomplete & np.isfinite(item))
    return y


@dataclass(frozen=True)
class Market:
    venue: str
    first: int
    names: tuple[str, ...]
    x: np.ndarray

    @property
    def days(self) -> int:
        return len(self.x) - WARM

    def __post_init__(self):
        if (
            self.venue not in {"kucoin", "binance"}
            or type(self.first) is not int
            or (self.first - PERIODS["test"][1]) % (7 * DAY)
            or self.days <= 0
            or self.days % 7
            or not isinstance(self.names, tuple)
            or tuple(sorted(set(self.names))) != self.names
            or not {"BTC", "ETH", "LTC"}.issubset(self.names)
            or any(not s.isalnum() or len(s) > 40 for s in self.names)
            or self.x.dtype != np.float64
            or self.x.shape != (len(self.x), len(self.names), 9)
        ):
            raise ValueError("Invalid daily panel")
        x = self.x
        complete = np.isfinite(x[:, :, CLOSE])
        if (
            np.isinf(x).any()
            or np.any(x <= 0)
            or np.any(np.isfinite(x[:, :, MARK]) & np.isfinite(x[:, :, INTRADAY]))
            or np.any(np.isfinite(x[:, :, HIGH:MARK]) != complete[:, :, None])
            or np.any((x[:, :, CLOSE] != x[:, :, MARK]) & complete)
            or np.any(x[:, :, CLOSE] > x[:, :, HIGH])
            or np.any(x[:, :, CLOSE] < x[:, :, LOW])
            or np.any(x[:, :, :3] < x[:, :, LOW, None])
            or np.any(x[:, :, :3] > x[:, :, HIGH, None])
        ):
            raise ValueError("Invalid spot quote")
        x.flags.writeable = False


def previous(m: Market) -> tuple[np.ndarray, np.ndarray]:
    """Return observed marks and ages without filling a hole from a later candle."""
    marks = m.x[:, :, MARK].copy()
    for col in (INTRADAY, 2, 1, 0):
        np.copyto(marks, m.x[:, :, col], where=~np.isfinite(marks))
    rows = np.arange(len(marks))[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(marks), rows, -1), axis=0)[WARM:]
    value = marks[np.maximum(last, 0), np.arange(len(m.names))]
    value[last < 0] = np.nan
    return value, rows[WARM:] - last


def match(tag: str, m: Market):
    if (m.venue, m.first, m.first + DAY * m.days, len(m.names)) != PERIODS[tag]:
        raise ValueError("Incomplete market sample")


def verify(root: Path, tag: str) -> str:
    if tag not in PERIODS:
        raise ValueError("Unexpected market")
    file = root / (tag + ".npz")
    sha = json.loads(file.with_suffix(".json").read_bytes())["sha"]
    if digest(file) != sha:
        raise ValueError("Market changed")
    return sha


def save(root: Path, tag: str, m: Market, sources: dict):
    match(tag, m)
    file = root / (tag + ".npz")
    if file.exists() or file.with_suffix(".json").exists():
        raise FileExistsError("New folder required")
    np.savez_compressed(file, venue=m.venue, first=m.first, names=m.names, x=m.x)
    write(file.with_suffix(".json"), {"sha": digest(file), "sources": sources})


def load(root: Path, tag: str) -> Market:
    verify(root, tag)
    with np.load(root / (tag + ".npz"), allow_pickle=False) as z:
        if (
            set(z.files) != {"venue", "first", "names", "x"}
            or z["first"].shape
            or z["first"].dtype.kind != "i"
            or z["names"].dtype.kind != "U"
        ):
            raise ValueError("Invalid market archive")
        m = Market(
            z["venue"].item(), z["first"].item(), tuple(z["names"].tolist()), z["x"]
        )
    match(tag, m)
    return m
