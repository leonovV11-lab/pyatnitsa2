"""Training-only combinations of diverse entry, clock and exit policies."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from research_barrier_data import Series
from research_barrier_grid import (
    EXITS,
    OFFSETS,
    PERIODS,
    SCHEDULES,
    Policy,
    schedules_table,
)
from research_barrier_signals import ENTRIES, FAMILIES, Candidates
from research_relay_grid import measure
from research_relay_mix import _bundle_label, _winners, combine, plans, rank, stats


@dataclass(frozen=True)
class Basket:
    method: str
    members: tuple[int, ...]

    def __post_init__(self):
        sizes = {"single": (1,), "equal": (2, 3), "tilt": (2,), "btc": (2,), "breadth": (2,)}
        if len(self.members) not in sizes.get(self.method, ()) or len(set(self.members)) != len(self.members):
            raise ValueError("Invalid portfolio")
        for code in self.members:
            Policy.decode(code)

    def fractions(self, btc: bool, breadth: bool) -> tuple[int, ...]:
        if self.method == "tilt":
            return (3, 1)
        if self.method in ("btc", "breadth"):
            take_first = btc if self.method == "btc" else breadth
            return (1, 0) if take_first else (0, 1)
        return (1,) * len(self.members)

    def describe(self) -> dict:
        return {"method": self.method, "members": [Policy.decode(c).describe() for c in self.members]}

    @classmethod
    def decode(cls, d: dict) -> Basket:
        item = cls(d["method"], tuple(q["code"] for q in d["members"]))
        if item.describe() != d:
            raise ValueError("Policy description has changed")
        return item


def build_pool(rows: np.ndarray, ids: np.ndarray, n: int, limit: int = 192) -> np.ndarray:
    if not len(ids) or limit < 1:
        raise ValueError("Empty candidate set")
    family = (ids // len(EXITS) % ENTRIES) // (ENTRIES // len(FAMILIES))
    period = ids // (len(EXITS) * ENTRIES * len(OFFSETS))
    target = min(limit, len(ids))
    bins = []
    for f in range(len(FAMILIES)):
        for t in range(len(PERIODS)):
            codes = ids[(family == f) & (period == t)]
            if not len(codes):
                continue
            m = rows[codes]
            active = (m["active"] >= 40) & (m["min_active"] >= 6)
            bins.append(codes[_winners(rank(m, n, active), target)])
    result = []
    for i in range(target):
        result.extend(int(b[i]) for b in bins if len(b) > i)
        if len(result) >= target:
            break
    return np.asarray(result[:target], dtype=np.int64)


def rebuild(ids: np.ndarray, z: Candidates, panels: list[Series]):
    """Reconstruct members without a grid row batch, before any portfolio search."""
    n = z.buys.shape[1]
    base, stress = np.ones((2, len(ids), n))
    active = np.zeros_like(base, dtype=bool)
    days = np.arange(n)
    policies = [Policy.decode(c) for c in ids]
    for i in range(len(SCHEDULES)):
        where = [j for j, x in enumerate(policies) if x.schedule == i]
        if not where:
            continue
        table = schedules_table(panels, i)
        for j in where:
            x = policies[j]
            for tick, slot in table.items():
                index = (x.exit, days, z.buys[x.entry, :, tick])
                base[j] *= slot.base[index]
                stress[j] *= slot.stress[index]
                active[j] |= slot.elapsed[index] > 0
        del table
    if not (np.all(base > 0) and np.all(stress > 0)):
        raise ValueError("Full loss in at least one scenario")
    return base, stress, active


def _merge(summary: dict, m: np.ndarray, n: int) -> None:
    s = stats(m, n)
    del s["median_total"]
    for k, v in s.items():
        if k in ("best_minimum", "maximum", "max_profitable"):
            summary[k] = max(summary.get(k, -np.inf), v)
        else:
            summary[k] = summary.get(k, 0) + v


def mix(
    ids: np.ndarray, z: Candidates, panels: list[Series], reference: np.ndarray
) -> tuple[list[Basket], dict]:
    base, stress, active = rebuild(ids, z, panels)
    measured = measure(base, stress)
    for k in measured.dtype.names or ():
        np.testing.assert_array_equal(measured[k], reference[k])
    years = np.cumsum([0] + [p.weeks for p in panels])
    found, records = portfolios(ids, base, stress, active, z.regimes[[1, 2]], years, measured)
    return [Basket(kind, members) for kind, members in found], records


def portfolios(
    ids: np.ndarray,
    base: np.ndarray,
    stress: np.ndarray,
    active: np.ndarray,
    regimes: np.ndarray,
    years: np.ndarray,
    measured: np.ndarray,
) -> tuple[list[tuple[str, tuple[int, ...]]], dict]:
    """Mix independently indexed, non-bankrupt curves on a common training calendar."""
    n = base.shape[1]
    if (
        len(ids) != len(base)
        or len(np.unique(ids)) != len(ids)
        or stress.shape != base.shape
        or active.shape != base.shape
        or regimes.shape != (2, n)
        or len(years) < 2
        or years[0] != 0
        or years[-1] != n
        or np.any(np.diff(years) <= 0)
        or np.any(base <= 0)
        or np.any(stress <= 0)
        or len(measured) != len(ids)
    ):
        raise ValueError("Invalid training panel")

    def eligible(flags):
        ok = flags.sum(axis=1) >= 40
        for first, end in pairwise(years):
            ok &= flags[:, first:end].sum(axis=1) >= 6
        return ok

    final: list[tuple[str, tuple[int, ...]]] = [
        ("single", (int(ids[j]),)) for j in _winners(rank(measured, n, eligible(active)), 16)
    ]
    records = {"single": stats(measured, n)}
    top: dict[str, list[list[tuple[float, str, tuple[int, ...]]]]] = {}
    for method, group in plans(len(ids)):
        label = _bundle_label(method, group.shape[1])
        b = combine(method, group, base, regimes)
        s = combine(method, group, stress, regimes)
        a = combine(method, group, active, regimes) > 0
        m = measure(b, s)
        _merge(records.setdefault(label, {}), m, n)
        scores = rank(m, n, eligible(a))
        for leaders, key in zip(top.setdefault(label, [[] for _ in scores]), scores, strict=True):
            for i in np.argsort(-key, kind="stable")[:16]:
                leaders.append((float(key[i]), method, tuple(int(c) for c in ids[group[i]])))
            leaders.sort(key=lambda t: -t[0])
            del leaders[16:]
    for leaders in top.values():
        group_top = {}
        for by_rank in zip(*leaders, strict=True):
            for _, kind, members in by_rank:
                group_top[kind, members] = None
        final.extend(list(group_top)[:16])
    return final, records
