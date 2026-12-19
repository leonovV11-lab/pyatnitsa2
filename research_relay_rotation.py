"""Forward allocation on a separate annual universe. Only previous weeks can change next Monday's picks."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_relay_cash import Cases, replay, summarize
from research_relay_data import HISTORY, HOUR, WEEK, Panel, consecutive
from research_relay_features import GATES, SCORES, features, scores
from research_relay_grid import STRIDE, Choices, Rule
from research_relay_mix import Bundle, split_paths
from research_relay_study import digest, load, manifest, stage, write
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

MODES = ("defensive", "ranked", "one")


@dataclass(frozen=True)
class Seats:
    selected: tuple[int, ...]
    capacity: int

    def __post_init__(self):
        if self.capacity not in (1, 4) or len(self.selected) > self.capacity:
            raise ValueError("Invalid portfolio capacity")
        if len({Rule.decode(i).family for i in self.selected}) != len(self.selected):
            raise ValueError("One rule per mechanism")


def reserved(panels: list[Panel], ids: np.ndarray) -> Choices:
    """The two shared anchors are indicators. They cannot be selected as trades."""
    consecutive(panels)
    n = sum(p.weeks for p in panels)
    picks = np.empty((len(ids), n, STRIDE), np.uint8)
    gates = np.empty((len(GATES), n, STRIDE), bool)
    first = 0
    for p in panels:
        inputs = features(p)
        inputs.main[:, :, :2] = np.nan
        w = slice(first, first + p.weeks)
        for i in range(0, len(ids), 32):
            rows = slice(i, i + 32)
            picks[rows, w] = scores(inputs, ids[rows]).reshape(-1, p.weeks, STRIDE)
        gates[:, w] = inputs.gates.reshape(len(GATES), p.weeks, STRIDE)
        first += p.weeks
        del inputs
    return Choices(picks, gates, ids.copy())


def rotation_scores(base: np.ndarray, stress: np.ndarray, active: np.ndarray, week: int):
    if (
        base.ndim != 2
        or base.shape != stress.shape
        or base.shape != active.shape
        or not 52 <= week <= base.shape[1]
    ):
        raise ValueError("Need aligned historic weeks")
    ok = active[:, week - 26 : week].sum(axis=1) >= 6
    values = []
    for a in (base, stress):
        previous = a[:, week - 52 : week]
        if not np.isfinite(previous).all() or np.any(previous < 0):
            raise ValueError("Corrupt trajectory")
        ok &= np.min(previous, axis=1) > 0
        clipped = np.log(np.clip(previous, 1e-12, 1.25))
        pair = []
        for length in (26, 52):
            block = clipped[:, -length:]
            pair.append((block.sum(axis=1) - block.max(axis=1)) / length)
        values.append(pair)
    fast, slow = np.minimum(values[0], values[1])
    return fast, slow, ok


def allocate(
    ids: np.ndarray, base: np.ndarray, stress: np.ndarray, active: np.ndarray, week: int, mode: str
) -> Seats:
    if mode not in MODES or len(ids) != len(base):
        raise ValueError("Invalid rotation policy or model list")
    fast, slow, valid = rotation_scores(base, stress, active, week)
    if mode != "ranked":
        valid &= (fast > 0) & (slow > 0)
    capacity = 1 if mode == "one" else 4
    families = {}
    for i in np.lexsort((ids, -(fast + slow))):
        if valid[i]:
            code = int(ids[i])
            families.setdefault(Rule.decode(code).family, code)
            if len(families) == capacity:
                break
    return Seats(tuple(families.values()), capacity)


def _step(p: Panel, z: Choices, allocation: Seats, case: str, nav: D, number: int):
    amount = nav * len(allocation.selected) / allocation.capacity
    reserve = nav - amount
    if not amount:
        unit = float(nav)
        return (
            {
                "start": p.first,
                "start_nav": unit,
                "end_nav": unit,
                "ratio": 0.0,
                "entries": 0,
                "net": 0.0,
                "gross": 0.0,
                "cost": 0.0,
                "hit": False,
                "skipped": 0,
                "missed": 0,
                "stale": 0,
                "lost": 0,
            },
            [],
            [unit] * 7,
            nav,
        )
    bundle = Bundle("single" if len(allocation.selected) == 1 else "equal", allocation.selected)
    book = replay([p], z, bundle, Cases[case], initial=amount)
    w = book["weeks"][0]
    # The unassigned fraction stays in the denominator, even in a one-rule week.
    end = reserve + D(str(w["end_nav"]))
    net = end - nav
    w.update(
        start_nav=float(nav),
        end_nav=float(end),
        ratio=float(net / nav),
        net=float(net),
        hit=bool(not w["lost"] and net >= nav * GOAL),
    )
    marks = [float(reserve + D(str(mark))) for mark in book["daily"]]
    return w, [{**t, "week": number} for t in book["trades"]], marks, end


def roll(panels: list[Panel], z: Choices, schedule: list[Seats], start: int, case: str) -> dict:
    consecutive(panels)
    if not (
        0 <= start < sum(p.weeks for p in panels)
        and len(schedule) + start == sum(p.weeks for p in panels)
        and z.picks.shape[1] == start + len(schedule)
        and case in Cases
    ):
        raise ValueError("Expected a complete calendar")
    if np.isin(z.picks, (1, 2)).any():
        raise ValueError("Cannot trade a shared anchor")
    weeks = []
    daily = []
    trades = []
    nav = BUDGET
    pos = 0
    for p in panels:
        for i in range(p.weeks):
            week = pos + i
            if week < start:
                continue
            on = Panel(
                p.first + i * WEEK * HOUR, p.symbols, p.x[i * WEEK : (i + 1) * WEEK + HISTORY], p.terms
            )
            subset = Choices(z.picks[:, week : week + 1], z.gates[:, week : week + 1], z.ids)
            allocation = schedule[week - start]
            row, orders, marks, nav = _step(on, subset, allocation, case, nav, week - start)
            row["members"] = list(allocation.selected)
            row["capacity"] = allocation.capacity
            weeks.append(row)
            daily.extend(marks)
            trades.extend(orders)
        pos += p.weeks
    return {"weeks": weeks, "trades": trades, "daily": daily, "summary": summarize(weeks, trades, daily)}


def ceiling(factors: np.ndarray) -> dict:
    """Perfect knowledge of each week's outcomes, with the option to hold cash."""
    if len(factors) < 4 or factors.ndim != 2 or not np.isfinite(factors).all() or (factors < 0).any():
        raise ValueError("Expected at least four complete paths")
    top = np.sort(np.maximum(factors, 1.0), axis=0)[-4:]
    goal = 1.0 + float(GOAL)
    return {
        "one": int(np.count_nonzero(top[-1] >= goal)),
        "four": int(np.count_nonzero(top.mean(axis=0) >= goal)),
        "minimum_one": float(top[-1].min() - 1),
        "minimum_four": float(top.mean(axis=0).min() - 1),
    }


def secondary(data: Path, other: Path, training: Path) -> dict:
    ids = np.array(json.loads(training.read_bytes())["pool"])
    if len(ids) != 192 or len(np.unique(ids)) != 192:
        raise ValueError("Expected the frozen development pool")
    panels = []
    traded = set()
    years = []
    for section in ("development", "validation", "test"):
        original = load(data, section)
        additional = load(other, section)
        years.extend(stage(section))
        for first, second in zip(original, additional, strict=True):
            traded.update(first.symbols)
            if traded.intersection(second.symbols[2:]):
                raise ValueError("Reserved names overlap the original cohort")
        panels.extend(additional)
        del original
    z = reserved(panels, np.unique(ids % SCORES))
    base, stress, active = split_paths(ids, z, panels)
    first = sum(p.weeks for p in panels[:3])
    cases = {}
    for mode in MODES:
        schedule = [allocate(ids, base, stress, active, t, mode) for t in range(first, base.shape[1])]
        cases[mode] = {key: roll(panels, z, schedule, first, key) for key in ("base", "stress")}
    return {
        "data": manifest(other, tuple(years)),
        "development": digest(training),
        "start": first,
        "rules": ids.tolist(),
        "series": {"base": base.tolist(), "stress": stress.tolist(), "active": active.tolist()},
        "ledgers": cases,
        "clairvoyant": ceiling(base[:, first:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "other", "run"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    training = args.run / "train-results.json"
    if digest(training) != json.loads((args.run / "short-list-lock.json").read_bytes())["digest"]:
        raise ValueError("Training shortlist changed")
    write(args.run / "rotation.json", secondary(args.data, args.other, training))


if __name__ == "__main__":
    main()
