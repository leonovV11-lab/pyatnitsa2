"""Lagged, settled funding information. No swap trades or funding income.

A day is the archive's calendar day in UTC+8, not the portfolio day.
A complete sequence is available only after its end plus three more days.
No interpolation over missing hours, unsupported contracts or rate changes.
"""

from __future__ import annotations

import csv
import gzip
import io
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_crossspot_data import _read
from research_launch_day_input import _root
from research_launch_day_source import DAY, origin
from research_launch_holdout_data import _file
from research_launch_okx_source import TICK_MS, sha

SOURCE = origin("2026-07-01")
STOP = origin("2026-12-29")
SHIFT = 8 * 12
FIELDS = ("settled_day_bp", "settled_three_days_bp", "settled_acceleration_bp")


@dataclass(frozen=True)
class Rates:
    first: int
    grid: np.ndarray
    usable: int
    incomplete: int
    events: int
    skipped: int


def assemble(events: Iterable[tuple[str, int, float]], names: tuple[str, ...]):
    if not names or tuple(sorted(set(names))) != names:
        raise ValueError("unordered instrument inventory")
    mapping = {k: i for i, k in enumerate(names)}
    slots = defaultdict(dict)
    first = (SOURCE + SHIFT) // DAY
    count = skip = 0
    for name, ms, rate in events:
        if (
            not re.fullmatch(r"[A-Z0-9]{1,20}", name)
            or ms % (12 * TICK_MS)
            or not SOURCE * TICK_MS <= ms < STOP * TICK_MS
            or not math.isfinite(rate)
            or abs(rate) > 1.0
        ):
            raise ValueError("invalid settled spot factor")
        if name not in mapping:
            skip += 1
            continue
        t = ms // TICK_MS + SHIFT
        day, hour = divmod(t, DAY)
        paid = slots[(day, mapping[name])]
        if hour in paid:
            raise ValueError("duplicate settlement")
        paid[hour] = rate
        count += 1
    size = (STOP + SHIFT) // DAY - first + 1
    data = np.full((size, len(names)), np.nan)
    usable = 0
    # Day 0 and the final day are partial UTC+8 coverages at the file edges.
    for (date, i), values in slots.items():
        if date <= first or date >= first + size - 1:
            continue
        if any(set(values) == set(range(0, DAY, h * 12)) for h in (1, 2, 4, 8)):
            data[date - first, i] = math.fsum(values.values()) * 10000.0
            usable += 1
    data.setflags(write=False)
    return Rates(first, data, usable, len(slots) - usable, count, skip)


def load(path: Path, pin: str, names: tuple[str, ...]):
    b = _read(_file(_root(path.parent, path.name)), 15_000_000)
    if sha(b) != pin:
        raise ValueError("changed funding input")
    with gzip.GzipFile(fileobj=io.BytesIO(b)) as stream:
        raw = stream.read(50_000_001)
    if len(raw) > 50_000_000:
        raise ValueError("oversized rate file")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    if next(reader, None) != ["coin", "ts_ms", "rate"]:
        raise ValueError("unexpected rate columns")
    return assemble(((k, int(t), float(r)) for k, t, r in reader), names)


def available(rates: Rates, ticks: np.ndarray, ids: np.ndarray):
    if (
        ticks.ndim != 1
        or ticks.shape != ids.shape
        or ticks.dtype.kind not in "iu"
        or ids.dtype.kind not in "iu"
        or (ids < 0).any()
        or (ids >= rates.grid.shape[1]).any()
    ):
        raise ValueError("invalid market key")
    # At the start of day d, d-4 has been closed for 72 hours.
    day = (ticks.astype(np.int64) + SHIFT) // DAY - 4 - rates.first
    values = np.full((len(ticks), 3), np.nan)
    for k in range(3):
        valid = (day >= k) & (day - k < len(rates.grid))
        values[valid, k] = rates.grid[day[valid] - k, ids[valid]]
    return np.column_stack(
        (values[:, 0], values.sum(1), values[:, 0] - values[:, 1:].mean(1))
    )
