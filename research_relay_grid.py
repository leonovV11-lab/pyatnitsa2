"""Fast relative-return screen. Only finalists use the constrained cash simulator."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from research_relay_data import HISTORY, OPEN, WEEK, Panel, consecutive
from research_relay_features import (
    AUX,
    CONFIRM,
    FAMILIES,
    GATES,
    SCORES,
    STEP,
    WEIGHTS,
    WINDOWS,
    confirm_count,
    features,
    scores,
)
from weekly_goal import WEEKLY_PROFIT_TARGET

STRIDE = WEEK // STEP
TARGET = 1.0 + float(WEEKLY_PROFIT_TARGET)
ASSUMPTIONS = ((0.002, 0.0015, 1), (0.004, 0.003, 3))


@dataclass(frozen=True)
class Schedule:
    hold: int
    offset: int


SCHEDULES = tuple(Schedule(h, s) for h in (12, 24, 36, 48, 72, 96) for s in range(0, 36, STEP))
GRID = len(SCHEDULES) * len(GATES) * SCORES


@dataclass(frozen=True)
class Rule:
    schedule: int
    gate: int
    score: int

    def __post_init__(self):
        if not (
            0 <= self.schedule < len(SCHEDULES) and 0 <= self.gate < len(GATES) and 0 <= self.score < SCORES
        ):
            raise ValueError("Invalid rule")

    @classmethod
    def decode(cls, code: int) -> Rule:
        idx, score = divmod(int(code), SCORES)
        schedule, gate = divmod(idx, len(GATES))
        return cls(schedule, gate, score)

    @property
    def code(self) -> int:
        return (self.schedule * len(GATES) + self.gate) * SCORES + self.score

    @property
    def family(self) -> int:
        return self.score // (len(WEIGHTS) * confirm_count() * len(WINDOWS))

    def describe(self) -> dict:
        q, weight = divmod(self.score, len(WEIGHTS))
        primary, conf = divmod(q, confirm_count())
        aux, second = divmod(conf, len(CONFIRM))
        slot = SCHEDULES[self.schedule]
        return {
            "code": self.code,
            "primary": FAMILIES[self.family],
            "hours": WINDOWS[primary % len(WINDOWS)],
            "confirm": AUX[aux],
            "confirm_hours": CONFIRM[second],
            "weight": WEIGHTS[weight],
            "gate": GATES[self.gate],
            "offset": slot.offset,
            "hold": slot.hold,
        }


def calendar(slot: Schedule) -> np.ndarray:
    return np.arange(slot.offset, WEEK - slot.hold - 3, slot.hold + STEP) // STEP


def numbers(first: int, end: int, limit: int) -> np.ndarray:
    if not 0 <= first < end <= limit:
        raise ValueError("Invalid range")
    return np.arange(first, end)


@dataclass(frozen=True)
class Choices:
    picks: np.ndarray
    gates: np.ndarray
    ids: np.ndarray

    def __post_init__(self):
        if (
            self.picks.ndim != 3
            or self.picks.shape[2] != STRIDE
            or self.picks.dtype != np.uint8
            or self.ids.shape != (len(self.picks),)
            or self.gates.shape != (len(GATES), *self.picks.shape[1:])
            or self.gates.dtype != bool
        ):
            raise ValueError("Expected ticker identifiers and gates on the same clock")


def choose(panels: list[Panel], ids: np.ndarray, block: int = 48) -> Choices:
    consecutive(panels)
    if block < 1 or ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Expected distinct score IDs and a positive chunk size")
    n = sum(p.weeks for p in panels)
    picks = np.empty((len(ids), n, STRIDE), dtype=np.uint8)
    gates = np.empty((len(GATES), n, STRIDE), dtype=bool)
    start = 0
    for p in panels:
        inputs = features(p)
        w = slice(start, start + p.weeks)
        for i in range(0, len(ids), block):
            here = slice(i, i + block)
            picks[here, w] = scores(inputs, ids[here]).reshape(-1, p.weeks, STRIDE)
        gates[:, w] = inputs.gates.reshape(len(GATES), p.weeks, STRIDE)
        start += p.weeks
        del inputs
    return Choices(picks, gates, ids.copy())


def revenue(relative, fee: float, impact: float):
    return relative * ((1.0 - fee) * (1.0 - impact) / ((1.0 + fee) * (1.0 + impact)))


def lookup(panels: list[Panel], slot: Schedule) -> np.ndarray:
    """Multipliers for each possible purchase. Missing entry is NaN, missing exit is zero."""
    ticks = calendar(slot) * STEP
    result = []
    for p in panels:
        anchor = HISTORY + np.arange(p.weeks)[:, None] * WEEK + ticks[None, :]
        matrix = np.ones((len(ASSUMPTIONS), p.weeks, len(ticks), len(p.symbols) + 1))
        for i, (fee, impact, delay) in enumerate(ASSUMPTIONS):
            entry = p.x[anchor + delay, :, OPEN]
            exit_price = p.x[anchor + delay + slot.hold, :, OPEN]
            matrix[i, :, :, 1:] = revenue(np.nan_to_num(exit_price) / entry, fee, impact)
        result.append(matrix)
    return np.concatenate(result, axis=1)


def batch_paths(z: Choices, table: np.ndarray, ticks: np.ndarray, selection: slice):
    """Output in gate-major, score-minor order. Non-overlap allows multiplication."""
    pick = np.ascontiguousarray(z.picks[selection][:, :, ticks])
    gates = np.ascontiguousarray(z.gates[:, :, ticks])
    shape = (-1, *pick.shape[1:])
    applied = np.where(gates[:, None], pick[None], 0).reshape(shape)
    w = np.arange(pick.shape[1])[:, None]
    t = np.arange(pick.shape[2])
    series = []
    executed = None
    for matrix in table:
        ret = matrix[w, t, pick]
        if executed is None:
            available = np.isfinite(ret)
            executed = np.where(available[None], applied.reshape(len(gates), *pick.shape), 0).reshape(shape)
        ret[np.isnan(ret)] = 1.0
        series.append(np.prod(np.where(gates[:, None], ret[None], 1.0).reshape(shape), axis=2))
    if executed is None:
        raise ValueError("No baseline fills")
    # No capital is available after a full write-off, even to a later slot of that week.
    failed = series[0] == 0.0
    if failed.any():
        lost = table[0][w, t, pick] == 0
        active_losses = (lost[None] & gates[:, None]).reshape(shape)
        flat = active_losses.reshape(len(executed), -1)
        stopped = np.flatnonzero(failed.any(axis=1))
        first_loss = flat[stopped].argmax(axis=1)
        logged = executed.reshape(len(executed), -1)
        logged[stopped] = np.where(np.arange(logged.shape[1]) <= first_loss[:, None], logged[stopped], 0)
        executed = logged.reshape(shape)
    return executed, _stop(series[0]), _stop(series[1])


def _stop(factors: np.ndarray) -> np.ndarray:
    dead = factors == 0
    if not dead.any():
        return factors
    before = np.maximum.accumulate(dead, axis=1)
    copy = factors.copy()
    copy[:, 1:] = np.where(before[:, :-1], 1.0, copy[:, 1:])
    return copy


def fingerprints(picks: np.ndarray, ticks: np.ndarray, hold: int) -> np.ndarray:
    """Canonical start times, instrument and duration. No parameter identity in the key."""
    size, n, _ = picks.shape
    key = np.zeros((size, n * STRIDE + 1), np.uint8)
    key[:, 1:].reshape(size, n, STRIDE)[:, :, ticks] = picks
    key[:, 0] = np.where(picks.any(axis=(1, 2)), hold, 0)
    # A collision would merge two paths, never inflate the distinct count.
    return np.fromiter((hashlib.sha256(row).digest()[:16] for row in key), dtype="V16", count=size)


METRICS = np.dtype(
    [
        (name if i == 0 else "s_" + name, kind)
        for i in range(2)
        for name, kind in (
            ("total", "f8"),
            ("hits", "i2"),
            ("adjusted", "f8"),
            ("draw", "f4"),
            ("losses", "i2"),
            ("worst", "f4"),
        )
    ]
)


def measure(base: np.ndarray, stress: np.ndarray) -> np.ndarray:
    """All weeks count. Drawdowns in the screen are sampled only on week boundaries."""
    if base.ndim != 2 or base.shape != stress.shape or base.shape[1] < 3:
        raise ValueError("Need aligned series")
    m = np.empty(len(base), dtype=METRICS)
    for prefix, z in (("", base), ("s_", stress)):
        if not np.isfinite(z).all() or (z < 0).any():
            raise ValueError("Invalid return factor")
        z = _stop(z)
        path = np.cumprod(z, axis=1)
        end = path[:, -1]
        m[prefix + "total"] = end - 1.0
        m[prefix + "hits"] = (z >= TARGET).sum(axis=1)
        peak = np.maximum.accumulate(np.maximum(path, 1.0), axis=1)
        m[prefix + "draw"] = 1.0 - (path / peak).min(axis=1)
        two = np.partition(z, -2, axis=1)[:, -2:]
        m[prefix + "adjusted"] = end / np.maximum(two[:, 0] * two[:, 1], 1e-300) - 1.0
        m[prefix + "losses"] = (z < 1.0).sum(axis=1)
        m[prefix + "worst"] = z.min(axis=1) - 1.0
    return m


FIELDS = np.dtype(
    METRICS.descr + [("entries", "i2"), ("active", "i2"), ("min_active", "i2"), ("digest", "V16")]
)


def screen(panels: list[Panel], z: Choices, path: Path, block: int = 64) -> np.memmap:
    """Run the full grid on the development period. Write out summary and path digest only."""
    consecutive(panels)
    if (
        z.picks.shape[:2] != (SCORES, sum(p.weeks for p in panels))
        or block < 1
        or not np.array_equal(z.ids, np.arange(SCORES))
    ):
        raise ValueError("Need the complete set of score trajectories")
    output = np.lib.format.open_memmap(path, mode="w+", shape=(GRID,), dtype=FIELDS)
    years = np.cumsum([0] + [p.weeks for p in panels])
    for idx, slot in enumerate(SCHEDULES):
        ticks = calendar(slot)
        table = lookup(panels, slot)
        for pos in range(0, SCORES, block):
            last = min(pos + block, SCORES)
            codes = (
                (idx * len(GATES) + np.arange(len(GATES))[:, None]) * SCORES + numbers(pos, last, SCORES)
            ).ravel()
            fills, b, s = batch_paths(z, table, ticks, slice(pos, last))
            records = np.empty(len(codes), dtype=FIELDS)
            stats = measure(b, s)
            for name in METRICS.names or ():
                records[name] = stats[name]
            records["entries"] = np.count_nonzero(fills, axis=(1, 2))
            active = (fills != 0).any(axis=2)
            records["active"] = active.sum(axis=1)
            records["min_active"] = np.minimum.reduce(
                [active[:, a:b].sum(axis=1) for a, b in pairwise(years)]
            )
            records["digest"] = fingerprints(fills, ticks, slot.hold)
            output[codes] = records
        output.flush()
        print(
            "Schedule",
            idx + 1,
            "of",
            len(SCHEDULES),
            "completed",
            (idx + 1) * len(GATES) * SCORES,
            flush=True,
        )
    return output
