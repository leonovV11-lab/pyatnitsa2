"""Screen disjoint cash slots. Triggers use completed closes. Orders use later opens."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from decimal import Decimal as D
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from research_barrier_data import BAR, HISTORY, TICK, WEEK, C, O, Series
from research_barrier_signals import (
    ENTRIES,
    FAMILIES,
    Candidates,
    choices,
    decode_entry,
)
from research_relay_grid import FIELDS, METRICS, measure, revenue

STOPS = (0.0, 0.015, 0.03, 0.05, 0.08)
TARGETS = (0.0, 0.04, 0.07, 0.12)
EXITS = tuple(product(STOPS, TARGETS, (False, True)))
PERIODS = (24, 48, 72, 144)
OFFSETS = (0, 6, 12, 18)
ASSUMPTIONS = ((0.002, 0.0015, 1), (0.004, 0.003, 4))
GRACE = 4
PER_WEEK = WEEK // TICK


@dataclass(frozen=True)
class Schedule:
    period: int
    offset: int

    def slots(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (h // 6, (min(self.period, 168 - h) - 3) * 4) for h in range(self.offset, 145, self.period)
        )


SCHEDULES = tuple(Schedule(h, s) for h in PERIODS for s in OFFSETS)
GRID = len(SCHEDULES) * ENTRIES * len(EXITS)


@dataclass(frozen=True)
class Policy:
    schedule: int
    entry: int
    exit: int

    def __post_init__(self):
        if not (
            0 <= self.schedule < len(SCHEDULES) and 0 <= self.entry < ENTRIES and 0 <= self.exit < len(EXITS)
        ):
            raise ValueError("Invalid rule")

    @classmethod
    def decode(cls, code: int) -> Policy:
        a, side = divmod(int(code), len(EXITS))
        return cls(*divmod(a, ENTRIES), side)

    @property
    def code(self) -> int:
        return (self.schedule * ENTRIES + self.entry) * len(EXITS) + self.exit

    @property
    def family(self) -> int:
        return self.entry // (ENTRIES // len(FAMILIES))

    def describe(self) -> dict:
        stop, target, trailing = EXITS[self.exit]
        plan = SCHEDULES[self.schedule]
        return dict(
            code=self.code,
            period=plan.period,
            offset=plan.offset,
            stop=stop,
            target=target,
            trailing=trailing,
            **decode_entry(self.entry),
        )


def consecutive(panels: list[Series]) -> None:
    if not panels or any(a.first + a.weeks * WEEK * BAR != b.first for a, b in pairwise(panels)):
        raise ValueError("Missing or repeated weeks")


def joined(panels: list[Series]) -> Candidates:
    consecutive(panels)
    parts = [choices(p) for p in panels]
    return Candidates(
        np.concatenate([t.buys for t in parts], axis=1), np.concatenate([t.regimes for t in parts], axis=1)
    )


@dataclass(frozen=True)
class Slot:
    base: np.ndarray
    stress: np.ndarray
    elapsed: np.ndarray


def _first(mask: np.ndarray, delay: int, end: int) -> np.ndarray:
    # First observed close is at entry + 1. Never exceed a scheduled exit.
    return np.where(mask.any(axis=2), np.minimum(end, mask.argmax(axis=2) + 1 + delay), end)


def _touch(value: np.ndarray, reference: np.ndarray, multiplier: float, higher: bool) -> np.ndarray:
    """Compare fast, resolving ties at decimal price precision (100 * 1.12 need not be 112)."""
    scale = round(multiplier * 1000)
    threshold = reference * (scale / 1000)
    result = value >= threshold if higher else value <= threshold
    near = np.abs(value - threshold) <= threshold * 1e-15
    if near.any():
        lhs = value[near]
        rhs = np.broadcast_to(reference, value.shape)[near]
        exact = [D(str(v)) * 1000 - D(str(r)) * scale for v, r in zip(lhs, rhs, strict=True)]
        result[near] = [x >= 0 if higher else x <= 0 for x in exact]
    return result


def _offsets(closes: np.ndarray, opening: np.ndarray, delay: int, end: int):
    stops = [
        end if not s else _first(_touch(closes, opening[:, :, None], 1 - s, False), delay, end) for s in STOPS
    ]
    targets = [
        end if not g else _first(_touch(closes, opening[:, :, None], 1 + g, True), delay, end)
        for g in TARGETS
    ]
    peak = np.fmax.accumulate(closes, axis=2)
    trailing = _first(
        _touch(peak, opening[:, :, None], 1.03, True) & _touch(closes, peak, 0.975, False), delay, end
    )
    times = np.empty((len(EXITS), *opening.shape), dtype=np.int16)
    for i, (loss, gain, trail) in enumerate(product(stops, targets, (False, True))):
        np.minimum(loss, gain, out=times[i], casting="unsafe")
        if trail:
            np.minimum(times[i], trailing, out=times[i])
    return times


def slot_table(panels: list[Series], tick: int, end: int) -> Slot:
    """Return lookup by exit rule, week and one-based ticker. Column zero holds cash."""
    if tick < 0 or end < 2 or tick * TICK + end + GRACE + 4 >= WEEK:
        raise ValueError("Would cross a weekly boundary")
    shape = (len(EXITS), sum(p.weeks for p in panels), max(len(p.symbols) for p in panels) + 1)
    elapsed = np.zeros(shape, dtype=np.uint16)
    base, stress = np.ones((2, *shape))
    pos = 0
    for p in panels:
        asset = np.arange(len(p.symbols))
        region = (slice(None), slice(pos, pos + p.weeks), slice(1, len(asset) + 1))
        idx = HISTORY + np.arange(p.weeks) * WEEK + tick * TICK
        for i, (fee, impact, delay) in enumerate(ASSUMPTIONS):
            entry = idx + delay
            raw = p.x[entry, :, O]
            close = p.x[entry[:, None] + np.arange(end), :, C].transpose(0, 2, 1)
            duration = _offsets(close, raw, delay, end)
            sale = p.x[entry[:, None] + duration, asset, O]
            for _ in range(GRACE):
                bad = ~np.isfinite(sale) & np.isfinite(raw)
                if not bad.any():
                    break
                duration[bad] += 1
                sale = p.x[entry[:, None] + duration, asset, O]
            (base, stress)[i][region] = np.where(
                np.isfinite(raw), revenue(np.nan_to_num(sale) / raw, fee, impact), 1.0
            )
            if i == 0:
                elapsed[region] = np.where(np.isfinite(raw), duration, 0)
        pos += p.weeks
    return Slot(base, stress, elapsed)


def schedules_table(panels: list[Series], code: int) -> dict[int, Slot]:
    return {tick: slot_table(panels, tick, end) for tick, end in SCHEDULES[code].slots()}


def _stop_after_zero(x: np.ndarray) -> np.ndarray:
    stopped = x == 0
    if stopped.any():
        x[:, 1:] = np.where(np.maximum.accumulate(stopped, axis=1)[:, :-1], 1.0, x[:, 1:])
    return stopped


def paths(slots: dict[int, Slot], buys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Record actual baseline purchases and durations. Collapse all trades after loss of principal."""
    count, n, width = buys.shape
    key = np.zeros((count, len(EXITS), n, width), dtype="<u2")
    base, stress = np.ones((2, count, len(EXITS), n))
    days = np.arange(n)
    for tick, slot in slots.items():
        picked = buys[:, :, tick]
        elapsed = slot.elapsed[:, days, picked].transpose(1, 0, 2)
        key[:, :, :, tick] = np.where(
            (elapsed > 0) & (base > 0), elapsed + picked.astype(np.uint16)[:, None, :] * WEEK, 0
        )
        for out, values in ((base, slot.base), (stress, slot.stress)):
            out *= values[:, days, picked].transpose(1, 0, 2)
    b, s = (x.reshape(-1, n) for x in (base, stress))
    filled = key.reshape(-1, n, width)
    _stop_after_zero(s)
    dead = _stop_after_zero(b)
    rows = np.flatnonzero(dead.any(axis=1))
    if len(rows):
        later = days > dead[rows].argmax(axis=1)[:, None]
        filled[rows] = np.where(later[:, :, None], 0, filled[rows])
    return filled, b, s


def fingerprints(fills: np.ndarray) -> np.ndarray:
    return np.fromiter((hashlib.sha256(row).digest()[:16] for row in fills), dtype="V16", count=len(fills))


def screen(panels: list[Series], z: Candidates, path: Path, block: int = 32) -> np.memmap:
    consecutive(panels)
    years = np.cumsum([0] + [p.weeks for p in panels])
    if path.exists() or block < 1 or z.buys.shape != (ENTRIES, years[-1], PER_WEEK):
        raise ValueError("Need a new file, aligned calendars and a positive chunk size")
    output = np.lib.format.open_memmap(path, mode="w+", shape=(GRID,), dtype=FIELDS)
    for i in range(len(SCHEDULES)):
        table = schedules_table(panels, i)
        for j in range(0, ENTRIES, block):
            fills, b, s = paths(table, z.buys[j : j + block])
            start = (i * ENTRIES + j) * len(EXITS)
            rows = output[start : start + len(fills)]
            perf = measure(b, s)
            for name in METRICS.names or ():
                rows[name] = perf[name]
            rows["entries"] = np.count_nonzero(fills, axis=(1, 2))
            active = (fills != 0).any(axis=2)
            rows["active"] = active.sum(axis=1)
            rows["min_active"] = np.minimum.reduce([active[:, a:b].sum(axis=1) for a, b in pairwise(years)])
            rows["digest"] = fingerprints(fills)
        output.flush()
        del table
        print(
            "Schedule", i + 1, "of", len(SCHEDULES), "completed", (i + 1) * ENTRIES * len(EXITS), flush=True
        )
    return output
