"""Optimistic daily surplus for predeclared V24/V25 opportunities, offline.

Each opportunity gets its whole known liquidity budget, free residual lots,
and a choice of two different entry mechanisms on each affected day.
This hindsight calculation must never be used to generate forecasts.
"""

from __future__ import annotations

import argparse
import csv
from decimal import ROUND_CEILING, Decimal, localcontext
from pathlib import Path

import numpy as np

from research_launch_adaptive_features import HOUR, STEP
from research_launch_adaptive_verify import require
from research_launch_barrier_ceiling import BUY, SCALE, post_entry
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_day_trade import BASE
from research_launch_holdout_data import _file
from research_launch_okx_fills import Grid, dec, floor_step, live, purchase
from research_launch_okx_source import active
from research_launch_resilience_book import validate
from research_launch_resilience_history import SERIES, calendar, panels
from research_launch_resting_study import load_plan
from research_launch_resting_tape import limit, targets

MODES = ("market", "passive", "mixed")
FIELDS = ("tick", "asset", "day", *MODES)
CHECK24 = {"raw": "market", "stable": "market", "fixed": "market"}
CHECK25 = {
    "market": "market",
    "covered": "market",
    "strict": "passive",
    "thin": "passive",
    "touch": "passive",
}


def paired(a: np.ndarray, g: Grid, t: int, ref: float, cap: float, i: int):
    """Tick is relative here. Path records are exported with absolute ticks."""
    if (
        t < 0
        or t % STEP
        or t >= len(a)
        or len(a) % DAY
        or a.shape != (len(a), 7)
        or i < 0
        or min(ref, cap) <= 0
        or not np.isfinite(ref + cap)
    ):
        raise ValueError("invalid opportunity")
    if t >= len(a) - HOUR:
        return []
    guard, bar = a[t], a[t + 1]
    if (
        not live(guard)
        or not live(bar)
        or abs(float(guard[3]) / ref - 1) > 0.005 + 1e-14
    ):
        return []
    market = {}
    passive = {}
    f = purchase(g, ref, cap, guard, bar, BASE)
    if f.steps:
        mid = max(dec(bar[0]), dec(bar[5]) / dec(bar[4]))
        ask = g.tick * (mid * BUY / g.tick).to_integral_value(rounding=ROUND_CEILING)
        require(float(ask) == f.price, "wrong market entry")
        market = {x.day: x.gain for x in post_entry(a, g, t, ask, f.steps, i)}
    bid = limit(g, ref, guard)
    if bid > 0:
        # Offer the whole bar with a buffer above actual participation.
        qty = g.lot * min(
            floor_step(dec(cap), bid * g.lot),
            floor_step(Decimal(".0101") * dec(bar[4]), g.lot),
        )
        steps = floor_step(qty - qty * dec(BASE.fee), g.lot)
        if steps:
            passive = {x.day: x.gain for x in post_entry(a, g, t, bid, steps, i)}
    rows = []
    for d in sorted(market.keys() | passive.keys()):
        m = market.get(d, 0)
        s = passive.get(d, 0)
        rows.append(
            {
                "tick": t,
                "asset": i,
                "day": d,
                "market": m,
                "passive": s,
                "mixed": max(m, s),
            }
        )
    return rows


def aggregate(start: int, stop: int, paths):
    n = (stop - start) // DAY
    if not 0 < n <= 366 or n * DAY != stop - start:
        raise ValueError("invalid period")
    days = [
        {"day": j, "date": stamp(start + j * DAY)[:10], **dict.fromkeys(MODES, 0)}
        for j in range(n)
    ]
    seen = set()
    for p in paths:
        j = p["day"]
        uid = (p["tick"], p["asset"], j)
        require(
            0 <= j < n
            and uid not in seen
            and p["mixed"] == max(p["market"], p["passive"])
            and all(isinstance(p[k], int) and p[k] >= 0 for k in MODES),
            "bad daily path",
        )
        seen.add(uid)
        for k in MODES:
            days[j][k] += p[k]
    accounts = {}
    with localcontext() as ctx:
        ctx.prec = 1024
        for k in MODES:
            wealth = Decimal(1000)
            total = 0
            missed = []
            prefix = []
            for r in days:
                minimum = wealth * Decimal(".05")
                wealth += minimum
                total += r[k]
                r["target_gain"] = float(minimum)
                r["target_nav"] = float(wealth)
                r[k + "_excluded"] = int(r[k] < minimum * SCALE)
                r[k + "_prefix"] = int(total < (wealth - 1000) * SCALE)
                if r[k + "_excluded"]:
                    missed.append(r["date"])
                if r[k + "_prefix"]:
                    prefix.append(r["date"])
            accounts[k] = {
                "days": n,
                "below_50": sum(r[k] < 50 * SCALE for r in days),
                "exclusions": len(missed),
                "prefix_exclusions": len(prefix),
                "first_failure": next(iter(missed), None),
                "first_prefix_failure": next(iter(prefix), None),
                "minimum_gain": min(r[k] for r in days) / SCALE,
                "upper_final": 1000 + total / SCALE,
                "required_final": float(wealth),
            }
    return days, accounts


def generate(history: Path, series: str, z, segments):
    _, start, stop = calendar(series)
    names = tuple(active())
    validate(z, start, stop, len(names))
    keys = targets(z, stop)
    ids = sorted({i for _, i, _ in keys})
    raw = {i: np.empty((stop - start, 7), np.float64) for i in ids}
    grids = None
    cursor = start
    for p, q in zip(panels(history, series), segments, strict=True):
        require(
            p.start == cursor
            and p.start < p.stop <= stop
            and p.names == names
            and (grids is None or grids == p.grids)
            and q
            == {"start": stamp(p.start), "stop": stamp(p.stop), "packets": p.packets},
            "different history",
        )
        grids = p.grids
        for i in ids:
            raw[i][cursor - start : p.stop - start] = p.raw[-(p.stop - cursor) :, i]
        cursor = p.stop
        del p
    if cursor != stop or grids is None:
        raise ValueError("truncated period")
    mask = (z["raw_rank"] > 0) & (z["tick"] < stop - HOUR)
    paths = []
    for (tick, i, _), price, cap in zip(
        keys, z["price"][mask], z["limit"][mask], strict=True
    ):
        rows = paired(raw[i], grids[i], tick - start, float(price), float(cap), i)
        paths.extend({**r, "tick": tick} for r in rows)
    return paths, len(keys)


def compare(path: Path, days, policy):
    entries = {k: {} for k in policy}
    schedule = {r["date"]: r for r in days}
    with _file(path).open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            k = row["policy"]
            if k not in policy:
                continue
            date = row["date"]
            require(
                date in schedule and date not in entries[k],
                "duplicate date or period mismatch",
            )
            value = schedule[date][policy[k]] / SCALE - (
                float(row["end"]) - float(row["start"])
            )
            require(value >= -1e-8, "daily gain exceeded upper")
            entries[k][date] = value
    require(
        all(set(q) == set(schedule) for q in entries.values()),
        "uncovered day or account",
    )
    return {k: min(q.values()) for k, q in entries.items()}


def run(series: str, history: Path, previous: Path, prior: str, dest: Path):
    _, start, stop = calendar(series)
    out = _root(dest.parent, dest.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a fresh folder")
    z, segments, _, _ = load_plan(previous, series, prior)
    paths, windows = generate(history, series, z, segments)
    days, accounts = aggregate(start, stop, paths)
    slack = compare(previous / "days.csv", days, CHECK24)
    out.mkdir(exist_ok=True, parents=True)
    write_rows(out / "paths.csv", paths, FIELDS)
    write_rows(out / "days.csv", days)
    doc = {
        "venue": "OKX spot",
        "series": series,
        "first": stamp(start),
        "stop": stamp(stop),
        "start": 1000.0,
        "previous_sha256": prior,
        "windows": windows,
        "paths": len(paths),
        "scale": SCALE,
        "accounts": accounts,
        "min_slack": slack,
        "sha256": {k: file_hash(out / k) for k in ("paths.csv", "days.csv")},
    }
    _save(out / "summary.json", doc)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=SERIES)
    p.add_argument("history", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("prior")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = run(a.series, a.history, a.previous, a.prior, a.output)
    print(a.series, doc["windows"], doc["paths"])
    for k, q in doc["accounts"].items():
        print(k, q["below_50"], q["exclusions"], q["upper_final"], q["first_failure"])


if __name__ == "__main__":
    main()
