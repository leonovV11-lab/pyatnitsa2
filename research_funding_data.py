"""Settled per-symbol rates, aligned to decisions strictly after their publication buffer."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from research_breadth_data import BAR, DATES, HOUR, WEEK, digest, midnight
from research_spot_portfolio import MSK

HOUR_MS = 1000 * HOUR
DAY_MS = 24 * HOUR_MS
UNIT = 10**12
MAX_GAP = 9 * HOUR_MS
STAGES = {"development": (2, 3, 4), "validation": (5, 6), "test": (7, 8)}
Event = tuple[int, float, float | None]


@dataclass(frozen=True)
class Archive:
    """Ragged lists, one per exact cash symbol. A missing mark is distinct from a missing rate."""

    first: int
    end: int
    names: tuple[str, ...]
    offsets: np.ndarray
    stamps: np.ndarray
    rates: np.ndarray
    marks: np.ndarray

    def __post_init__(self):
        n = len(self.names)
        t = datetime.fromtimestamp(self.first, MSK)
        length = self.end - self.first
        if (
            t.weekday() != 0
            or t.hour
            or t.minute
            or t.second
            or t.microsecond
            or not WEEK * BAR <= length <= 54 * WEEK * BAR
            or length % (WEEK * BAR)
            or not 4 <= n <= 1200
            or self.names[:2] != ("BTC", "ETH")
            or len(set(self.names)) != n
            or any(not v.isalnum() or len(v) > 32 or v.upper() != v for v in self.names)
            or self.offsets.shape != (n + 1,)
            or self.offsets.dtype != np.int64
            or self.offsets[0] != 0
            or self.offsets[-1] != self.stamps.size
            or np.any(self.offsets[1:] < self.offsets[:-1])
            or np.any(np.diff(self.offsets) > 100_000)
            or self.stamps.ndim != 1
            or self.stamps.dtype != np.int64
            or self.rates.shape != self.stamps.shape
            or self.rates.dtype != np.int64
            or self.marks.shape != self.stamps.shape
            or self.marks.dtype != np.float64
            or np.any(self.stamps < self.first * 1000 - 8 * DAY_MS)
            or np.any(self.stamps >= self.end * 1000)
            or np.any(self.rates <= -UNIT)
            or np.any(self.rates >= UNIT)
            or np.isinf(self.marks).any()
            or np.any(self.marks <= 0)
        ):
            raise ValueError("Invalid calendar, symbols or rate observations")
        for a, b in zip(self.offsets[:-1], self.offsets[1:], strict=True):
            if np.any(np.diff(self.stamps[a:b]) <= 0):
                raise ValueError("Unordered or repeated funding event")
        for x in (self.offsets, self.stamps, self.rates, self.marks):
            x.flags.writeable = False


def pack(
    first: int, end: int, names: tuple[str, ...], rows: Mapping[str, Sequence[Event]]
) -> Archive:
    if set(rows) != set(names):
        raise ValueError("Wrong universe")
    offsets = np.cumsum([0] + [len(rows[k]) for k in names], dtype=np.int64)
    t = np.empty(offsets[-1], dtype=np.int64)
    v = np.empty_like(t)
    m = np.empty(len(t))
    for j, k in enumerate(names):
        for i, (stamp, r, mark) in enumerate(rows[k], int(offsets[j])):
            if (
                type(stamp) is not int
                or not np.isfinite(r)
                or abs(r) >= 1
                or (mark is not None and not np.isfinite(mark))
            ):
                raise ValueError("Invalid record")
            rate = round(r * UNIT)
            if rate / UNIT != r:
                raise ValueError("Unrepresentable rate")
            t[i], v[i], m[i] = stamp, rate, np.nan if mark is None else mark
    return Archive(first, end, names, offsets, t, v, m)


def save(a: Archive, path: Path) -> None:
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            first=a.first,
            end=a.end,
            names=a.names,
            offsets=a.offsets,
            stamps=a.stamps,
            rates=a.rates,
            marks=a.marks,
            unit=UNIT,
        )


def snapshot(root: Path, i: int) -> str:
    if i not in range(2, len(DATES) - 1):
        raise ValueError("Invalid year")
    file = root / f"rates{i}.npz"
    sha = digest(file)
    if json.loads(file.with_suffix(".json").read_bytes())["sha"] != sha:
        raise ValueError("Changed rate snapshot")
    return sha


def load(root: Path, i: int) -> Archive:
    snapshot(root, i)
    with np.load(root / f"rates{i}.npz", allow_pickle=False) as t:
        if (
            set(t.files)
            != {"first", "end", "names", "offsets", "stamps", "rates", "marks", "unit"}
            or any(
                t[k].shape or t[k].dtype.kind != "i" for k in ("first", "end", "unit")
            )
            or int(t["unit"]) != UNIT
        ):
            raise ValueError("Unexpected rate fields")
        out = Archive(
            int(t["first"]),
            int(t["end"]),
            tuple(t["names"].tolist()),
            t["offsets"],
            t["stamps"],
            t["rates"],
            t["marks"],
        )
    if (out.first, out.end) != (midnight(DATES[i]), midnight(DATES[i + 1])):
        raise ValueError("Misaligned rate history")
    return out


def align(t: np.ndarray, v: np.ndarray, m: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Last day, previous day, mean of preceding six days and last mark. No right endpoint."""
    out = np.full((len(cut), 4), np.nan)
    if len(t) < 21:
        return out
    a, b, c, d = np.searchsorted(
        t, cut[None] - np.array([7, 2, 1, 0])[:, None] * DAY_MS, side="left"
    )
    # Prefix of bad adjacent gaps. The interval beginning before a is not in this window.
    gaps = np.r_[0, np.cumsum(np.diff(t) > MAX_GAP)]
    first = np.minimum(a, len(t) - 1)
    last = np.maximum(d - 1, 0)
    valid = (
        (d - a >= 21)
        & (d - c >= 3)
        & (t[first] - (cut - 7 * DAY_MS) <= MAX_GAP)
        & (cut - t[last] <= MAX_GAP)
        & (gaps[last] == gaps[first])
    )
    prefix = np.r_[0, np.cumsum(v, dtype=np.int64)]
    out[valid, 0] = ((prefix[d] - prefix[c]) / UNIT)[valid]
    out[valid, 1] = ((prefix[c] - prefix[b]) / UNIT)[valid]
    out[valid, 2] = ((prefix[c] - prefix[a]) / (6 * UNIT))[valid]
    out[valid, 3] = m[last[valid]]
    return out


def project(a: Archive, lag: int) -> np.ndarray:
    if lag not in (1, 13):
        raise ValueError("Invalid publication buffer")
    cut = (np.arange(a.first, a.end, BAR, dtype=np.int64) - lag * HOUR) * 1000
    out = np.full((len(cut), len(a.names), 4), np.nan)
    for j, (s, e) in enumerate(zip(a.offsets[:-1], a.offsets[1:], strict=True)):
        if e - s >= 21:
            out[:, j] = align(a.stamps[s:e], a.rates[s:e], a.marks[s:e], cut)
    return out
