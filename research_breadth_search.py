"""One-week-at-a-time rankings, candidate search and simple hindsight checks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from research_barrier_mix import portfolios
from research_breadth_data import BAR, DATES, WEEK, Frame, midnight, reserved
from research_breadth_features import Context, context
from research_breadth_model import (
    CAPACITY,
    FILTERS,
    HORIZONS,
    METHODS,
    SCHEDULES,
    SIZES,
    Forecast,
    rankings,
    raw_stats,
    returns,
)
from research_relay_grid import FIELDS, METRICS, TARGET, measure
from research_relay_mix import _winners, rank, stats, training_ids

GRID = len(SCHEDULES) * len(METHODS) * len(FILTERS) * len(SIZES)
PER = GRID // len(SCHEDULES)


@dataclass(frozen=True)
class Orders:
    valid: np.ndarray
    regimes: tuple[bool, bool]
    orders: dict[int, np.ndarray]


def week(p: Frame, w: int, models: dict[int, Forecast], mode: str, inputs: Context | None = None) -> Orders:
    if mode not in ("core", "reserved", "all"):
        raise ValueError("Invalid universe")
    c = inputs if inputs is not None else context(p, w, mode == "core")
    excluded = np.array([reserved(k) for k in p.names])
    mask = {"core": ~excluded, "all": np.ones_like(excluded), "reserved": excluded}[mode]
    chosen = {h: rankings(c, models[h], mask) for h in HORIZONS}
    return Orders(c.valid & mask[None], c.regimes, chosen)


def settled(p: Frame, w: int, core: Context):
    hand = np.array([reserved(k) for k in p.names])
    if core.valid[:, hand].any():
        raise ValueError("Held-out instrument in calibration")
    return {h: raw_stats(core, returns(p, w, h), h) for h in HORIZONS}


@dataclass(frozen=True)
class Rule:
    schedule: int
    method: int
    gate: int
    size: int

    @classmethod
    def decode(cls, code: int) -> Rule:
        if not 0 <= code < GRID:
            raise ValueError("Invalid allocation")
        a, size = divmod(int(code), len(SIZES))
        b, gate = divmod(a, len(FILTERS))
        return cls(*divmod(b, len(METHODS)), gate, SIZES[size])

    @property
    def code(self) -> int:
        return ((self.schedule * len(METHODS) + self.method) * len(FILTERS) + self.gate) * len(
            SIZES
        ) + SIZES.index(self.size)

    def picks(self, z: Orders, tick: int) -> np.ndarray:
        h, _, ticks = SCHEDULES[self.schedule]
        if tick not in ticks:
            raise ValueError("Entry outside the clock")
        return z.orders[h][tick, self.method, self.gate, : self.size]

    def describe(self) -> dict:
        span, offset, _ = SCHEDULES[self.schedule]
        return {
            "code": self.code,
            "hours": span * 6,
            "offset": offset * 6,
            "size": self.size,
            "method": METHODS[self.method],
            "gate": FILTERS[self.gate],
        }


@dataclass(frozen=True)
class Portfolio:
    method: str
    members: tuple[int, ...]

    def __post_init__(self):
        n = len(self.members)
        sizes = {"single": (1,), "equal": (2, 3), "tilt": (2,), "btc": (2,), "breadth": (2,)}
        if n not in sizes.get(self.method, ()) or len(set(self.members)) != n:
            raise ValueError("Invalid portfolio")
        for code in self.members:
            Rule.decode(code)

    def fractions(self, btc: bool, breadth: bool) -> tuple[int, ...]:
        if self.method == "tilt":
            return (3, 1)
        if self.method in ("btc", "breadth"):
            take_first = btc if self.method == "btc" else breadth
            return (1, 0) if take_first else (0, 1)
        return (1,) * len(self.members)

    def describe(self) -> dict:
        return {"method": self.method, "members": [Rule.decode(c).describe() for c in self.members]}

    @classmethod
    def decode(cls, d: dict) -> Portfolio:
        b = cls(d["method"], tuple(m["code"] for m in d["members"]))
        if b.describe() != d:
            raise ValueError("Modified rule")
        return b


def screen_week(p: Frame, w: int, z: Orders):
    """No leverage. At each slot, spare weights return a factor of one and all positions settle."""
    base, stress = np.ones((2, GRID))
    key = np.zeros((GRID, WEEK, CAPACITY + 1), dtype="<u2")
    counts = np.zeros(GRID, dtype=np.int16)
    writeoffs = np.zeros((2, GRID), dtype=bool)
    table = {h: returns(p, w, h) for h in HORIZONS}
    for clock, (h, _, ticks) in enumerate(SCHEDULES):
        ret = table[h]
        first = clock * PER
        picks = z.orders[h][list(ticks)].reshape(len(ticks), -1, CAPACITY)
        if np.any(picks > len(p.names)):
            raise ValueError("Unknown instrument")
        times = np.asarray(ticks)[:, None, None]
        pos = picks.astype(np.int32) - 1
        executed = np.where((picks > 0) & ret.active[times, pos], picks, 0)
        factors = [np.where(picks > 0, x[times, pos], 1.0) for x in (ret.base, ret.stress)]
        for idx, size in enumerate(SIZES):
            rows = np.arange(first + idx, first + PER, len(SIZES))
            filled = executed[:, :, :size]
            for k, (output, series) in enumerate(zip((base, stress), factors, strict=True)):
                portion = series[:, :, :size]
                slot = np.mean(portion, axis=2)
                output[rows] = np.prod(slot, axis=0)
                writeoffs[k, rows] = (portion == 0).any(axis=(0, 2))
                if not k and (slot == 0).any():
                    alive = np.ones_like(slot, dtype=bool)
                    alive[1:] = np.logical_and.accumulate(slot[:-1] > 0, axis=0)
                    filled = np.where(alive[:, :, None], filled, 0)
            counts[rows] = np.count_nonzero(filled, axis=(0, 2))
            key[rows, np.array(ticks)[:, None], 0] = np.where(filled.any(axis=2), 8 * h + size, 0)
            key[rows, np.array(ticks)[:, None], 1 : size + 1] = np.sort(filled, axis=2)
    return base, stress, counts, key, writeoffs


def diagnostic(p: Frame, w: int, z: Orders) -> list[float]:
    """The best weekly factor per number of seats with perfect next-price information, fractional lots."""
    table = {h: returns(p, w, h).base for h in HORIZONS}
    result = np.ones(len(SIZES))
    for h, _, ticks in SCHEDULES:
        eligible = np.where(z.valid[list(ticks)], table[h][list(ticks)], 1.0)
        ideal = np.sort(np.maximum(eligible, 1.0), axis=1)[:, -CAPACITY:]
        for j, k in enumerate(SIZES):
            result[j] = max(result[j], float(np.prod(ideal[:, -k:].mean(axis=1))))
    return result.tolist()


class History:
    def __init__(self, n: int):
        self.base, self.stress = np.ones((2, GRID, n))
        self.regimes = np.zeros((2, n), bool)
        self.losses = np.zeros((2, GRID, n), bool)
        self.dead = np.zeros((2, GRID), bool)
        self.count = np.zeros((GRID, n), dtype=np.int16)
        self.hashes = [hashlib.sha256() for _ in range(GRID)]
        self.first: int | None = None
        self.done = 0

    def append(self, p: Frame, w: int, z: Orders):
        stamp = p.first + w * WEEK * BAR
        i = self.done
        if self.first is None:
            self.first = stamp
        if stamp != self.first + i * WEEK * BAR or i >= self.base.shape[1]:
            raise ValueError("Unexpected week")
        b, s, trades, key, writeoffs = screen_week(p, w, z)
        self.losses[:, :, i] = writeoffs & ~self.dead
        trades[self.dead[0]] = 0
        key[self.dead[0]] = 0
        b[self.dead[0]] = 1.0
        s[self.dead[1]] = 1.0
        self.dead[0] |= b == 0.0
        self.dead[1] |= s == 0.0
        self.base[:, i] = b
        self.stress[:, i] = s
        self.count[:, i] = trades
        self.regimes[:, i] = z.regimes
        for digest, row in zip(self.hashes, key, strict=True):
            digest.update(row)
        self.done += 1

    def records(self, years: np.ndarray) -> np.ndarray:
        if (
            self.done != self.base.shape[1]
            or len(years) < 2
            or years[0] != 0
            or years[-1] != self.done
            or np.any(np.diff(years) <= 0)
        ):
            raise ValueError("Incomplete history")
        m = measure(self.base, self.stress)
        out = np.empty(GRID, dtype=np.dtype(FIELDS.descr + [("written_off", "?")]))
        out["written_off"] = self.losses.any(axis=(0, 2))
        for i, (k, values) in enumerate((("hits", self.base), ("s_hits", self.stress))):
            m[k] = ((values >= TARGET) & ~self.losses[i]).sum(axis=1)
        for k in METRICS.names or ():
            out[k] = m[k]
        out["entries"] = self.count.sum(axis=1)
        out["active"] = (self.count > 0).sum(axis=1)
        out["min_active"] = np.minimum.reduce(
            [(self.count[:, a:b] > 0).sum(axis=1) for a, b in pairwise(years)]
        )
        out["digest"] = np.fromiter((h.digest()[:16] for h in self.hashes), dtype="V16", count=GRID)
        return out


def eligible_ids(rows: np.ndarray) -> np.ndarray:
    usable = np.flatnonzero(~rows["written_off"])
    return usable[training_ids(rows[usable])]


def portfolio_pool(rows: np.ndarray, n: int, limit: int = 192) -> np.ndarray:
    usable = eligible_ids(rows)
    count = min(len(usable), limit)
    if count < 3:
        raise ValueError("Insufficient solvent rules")
    horizon = usable // (4 * PER)
    method = (usable % PER) // (len(FILTERS) * len(SIZES))
    bins = []
    for j in range(len(METHODS)):
        for t in range(len(HORIZONS)):
            ids = usable[(method == j) & (horizon == t)]
            if not len(ids):
                continue
            r = rows[ids]
            score = rank(r, n, (r["active"] >= 40) & (r["min_active"] >= 6))
            bins.append(ids[_winners(score, count)])
    result = []
    for i in range(count):
        result.extend(int(b[i]) for b in bins if len(b) > i)
        if len(result) >= count:
            break
    return np.array(result[:count])


def choose(history: History, years: np.ndarray) -> dict:
    if history.first != midnight(DATES[1]) or history.done != 208:
        raise ValueError("Only development weeks may be searched")
    rows = history.records(years)
    n = history.done
    ids = portfolio_pool(rows, n)
    shortlisted, records = portfolios(
        ids, history.base[ids], history.stress[ids], history.count[ids] > 0, history.regimes, years, rows[ids]
    )
    final = [Portfolio(method, members).describe() for method, members in shortlisted]
    return {
        "configs": stats(rows, n),
        "usable": stats(rows[eligible_ids(rows)], n),
        "any_writeoff": int(rows["written_off"].sum()),
        "pool": ids.tolist(),
        "combinations": records,
        "finalists": final,
        "blown_base": int((rows["worst"] <= -1).sum()),
        "blown_stress": int((rows["s_worst"] <= -1).sum()),
    }
