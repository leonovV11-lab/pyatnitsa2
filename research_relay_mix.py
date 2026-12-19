"""Training-only model reduction and cash-conserving portfolio combinations."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations, islice, pairwise

import numpy as np

from research_relay_data import Panel, consecutive
from research_relay_features import FAMILIES, GATES, SCORES
from research_relay_grid import SCHEDULES, Choices, Rule, calendar, lookup, measure


@dataclass(frozen=True)
class Bundle:
    method: str
    members: tuple[int, ...]

    def __post_init__(self):
        n = len(self.members)
        allowed = {"single": (1,), "equal": range(2, 17), "tilt": (2,), "btc": (2,), "breadth": (2,)}
        if n not in allowed.get(self.method, ()) or len(set(self.members)) != n:
            raise ValueError("Invalid collection of rules")
        for code in self.members:
            Rule.decode(code)

    def fractions(self, btc: bool, breadth: bool) -> tuple[int, ...]:
        """Integer ratio of starting cash each Monday. Only signals known at that time."""
        if self.method == "tilt":
            return (3, 1)
        if self.method in ("btc", "breadth"):
            take_first = btc if self.method == "btc" else breadth
            return (1, 0) if take_first else (0, 1)
        return (1,) * len(self.members)

    def describe(self) -> dict:
        return {"method": self.method, "members": [Rule.decode(c).describe() for c in self.members]}


def order_map(z: Choices, codes: np.ndarray) -> dict[int, np.ndarray]:
    """Map score IDs to proposed entries. Zero means cash and BTC is one."""
    positions = {int(s): i for i, s in enumerate(z.ids)}
    out = {}
    for c in codes:
        rule = Rule.decode(c)
        if rule.score not in positions:
            raise ValueError("Missing selected model")
        ticks = calendar(SCHEDULES[rule.schedule])
        out[int(c)] = np.where(z.gates[rule.gate][:, ticks], z.picks[positions[rule.score]][:, ticks], 0)
    return out


def split_paths(codes: np.ndarray, z: Choices, panels: list[Panel]):
    """Rebuild short-listed rules independently from the chunked search."""
    consecutive(panels)
    n = sum(p.weeks for p in panels)
    orders = order_map(z, codes)
    base, stress = np.empty((2, len(codes), n))
    active = np.zeros_like(base, dtype=bool)
    by_code = {int(code): j for j, code in enumerate(codes)}
    for index, schedule in enumerate(SCHEDULES):
        group = [k for k in orders if Rule.decode(k).schedule == index]
        if not group:
            continue
        table = lookup(panels, schedule)
        for k in group:
            pick = orders[k]
            scenario = table[:, np.arange(n)[:, None], np.arange(pick.shape[1]), pick]
            j = by_code[k]
            active[j] = ((pick > 0) & np.isfinite(scenario[0])).any(axis=1)
            base[j], stress[j] = np.prod(np.where(np.isnan(scenario), 1.0, scenario), axis=2)
    return base, stress, active


def training_ids(rows: np.ndarray) -> np.ndarray:
    """One representative for each non-bankrupt path. Tie break by smallest code."""
    ok = np.flatnonzero((rows["worst"] > -1.0) & (rows["s_worst"] > -1.0) & (rows["active"] > 0))
    _, where = np.unique(rows["digest"][ok], return_index=True)
    return np.sort(ok[where])


def rank(m: np.ndarray, n: int, active: np.ndarray) -> tuple[np.ndarray, ...]:
    """Three pre-specified rankings. Poor, sparse or fragile paths cannot outrank sound ones."""
    draw = np.maximum(m["draw"], m["s_draw"])
    hits = np.minimum(m["hits"], m["s_hits"])
    adjusted = np.minimum(m["adjusted"], m["s_adjusted"])
    worst = np.minimum(m["total"], m["s_total"])
    valid = active & (draw < 0.65) & (m["worst"] > -1.0) & (m["s_worst"] > -1.0)
    tier = np.where(valid, 1 + (worst > 0).astype(int) + (adjusted > 0).astype(int), 0)
    balance = np.log(np.maximum(1 + adjusted, 1e-10)) - 1.5 * draw + 2 * hits / n
    return (
        tier * 1000 + balance,
        tier * 1000 + hits + 0.01 * balance,
        tier * 1000 + np.log(np.maximum(1 + worst, 1e-10)) - 0.25 * draw,
    )


def stats(m: np.ndarray, n: int) -> dict:
    if not len(m):
        return {"count": 0}
    return {
        "count": len(m),
        "positive": int((m["total"] > 0).sum()),
        "both_positive": int(((m["total"] > 0) & (m["s_total"] > 0)).sum()),
        "both_adjusted": int(((m["adjusted"] > 0) & (m["s_adjusted"] > 0)).sum()),
        "every": int((m["hits"] == n).sum()),
        "maximum": int(m["hits"].max()),
        "max_profitable": int(m["hits"][m["total"] > 0].max(initial=0)),
        "best_minimum": float(m["worst"].max()),
        "median_total": float(np.median(m["total"])),
    }


def _winners(orders: tuple[np.ndarray, ...], limit: int) -> list[int]:
    """Rotate among rankings. A repeated code uses one place."""
    pool = {}
    for choices in zip(*[np.argsort(-key, kind="stable")[:limit] for key in orders], strict=True):
        for i in choices:
            pool[int(i)] = None
            if len(pool) == limit:
                return list(pool)
    return list(pool)


def build_pool(rows: np.ndarray, ids: np.ndarray, n: int, limit: int = 192) -> np.ndarray:
    if not len(ids) or limit < 1:
        raise ValueError("No rules to combine")
    family = (ids % SCORES) // (SCORES // len(FAMILIES))
    target = min(limit, len(ids))
    bins = []
    for group in range(len(FAMILIES)):
        codes = ids[family == group]
        if not len(codes):
            continue
        m = rows[codes]
        active = (m["active"] >= 30) & (m["min_active"] >= 6)
        order = _winners(rank(m, n, active), target)
        bins.append(codes[order])
    result = []
    for i in range(target):
        result.extend(int(b[i]) for b in bins if len(b) > i)
        if len(result) >= target:
            break
    return np.asarray(result[:target], dtype=np.int64)


def plans(n: int, block: int = 1024) -> Iterator[tuple[str, np.ndarray]]:
    if n < 3 or n > 1000 or block < 1:
        raise ValueError("Need at least three members and bounded chunks")
    for size in (2, 3):
        items = combinations(range(n), size)
        while chunk := list(islice(items, block)):
            a = np.asarray(chunk, dtype=np.int16)
            yield "equal", a
            if size == 2:
                for method in ("tilt", "btc", "breadth"):
                    yield method, a
                    yield method, a[:, ::-1]


def combine(method: str, group: np.ndarray, values: np.ndarray, regimes: np.ndarray) -> np.ndarray:
    if method == "equal":
        return np.mean(values[group], axis=1)
    left, right = values[group[:, 0]], values[group[:, 1]]
    if method == "tilt":
        return 0.75 * left + 0.25 * right
    if method not in ("btc", "breadth"):
        raise ValueError("Unknown combination")
    return np.where(regimes[int(method == "breadth")], left, right)


def _bundle_label(method: str, width: int) -> str:
    if method in ("btc", "breadth"):
        return "regime"
    return "pair" if width == 2 else "triple"


def mix(ids: np.ndarray, z: Choices, panels: list[Panel], reference: np.ndarray) -> tuple[list[Bundle], dict]:
    """No validation or test results are accepted by the optimizer."""
    base, stress, active = split_paths(ids, z, panels)
    n = base.shape[1]
    measured = measure(base, stress)
    for name in measured.dtype.names or ():
        np.testing.assert_array_equal(measured[name], reference[name])
    if not (np.all(base > 0) and np.all(stress > 0)):
        raise ValueError("A bankrupt member cannot re-enter through an ensemble")
    regimes = z.gates[[GATES.index("btc_up"), GATES.index("broad")], :, 0]
    years = np.cumsum([0] + [p.weeks for p in panels])
    finalists = [
        Bundle("single", (int(ids[i]),))
        for i in _winners(rank(measured, n, (reference["active"] >= 30) & (reference["min_active"] >= 6)), 16)
    ]
    records = {"single": stats(measured, n)}
    top: dict[str, list[list[tuple[float, str, tuple[int, ...]]]]] = {}
    for method, group in plans(len(ids)):
        label = _bundle_label(method, group.shape[1])
        b = combine(method, group, base, regimes)
        s = combine(method, group, stress, regimes)
        a = combine(method, group, active, regimes) > 0
        m = measure(b, s)
        outcome = stats(m, n)
        del outcome["median_total"]
        summary = records.setdefault(label, {})
        for name, value in outcome.items():
            if name in ("best_minimum", "maximum", "max_profitable"):
                summary[name] = max(summary.get(name, -np.inf), value)
            else:
                summary[name] = summary.get(name, 0) + value
        ok = a.sum(axis=1) >= 30
        for start, end in pairwise(years):
            ok &= a[:, start:end].sum(axis=1) >= 6
        scores = rank(m, n, ok)
        best = top.setdefault(label, [[] for _ in scores])
        for leaders, key in zip(best, scores, strict=True):
            for i in np.argsort(-key, kind="stable")[:16]:
                leaders.append((float(key[i]), method, tuple(int(c) for c in ids[group[i]])))
            leaders.sort(key=lambda t: -t[0])
            del leaders[16:]
    for label, leaders in top.items():
        seen = {}
        for by_rank in zip(*leaders, strict=True):
            for _, kind, members in by_rank:
                b = Bundle(kind, members)
                seen[b] = None
        finalists.extend(list(seen)[:15])
    first = {}
    for code in ids:
        first.setdefault(Rule.decode(code).family, int(code))
    if len(first) > 1:
        finalists.append(Bundle("equal", tuple(first.values())))
    return finalists, records
