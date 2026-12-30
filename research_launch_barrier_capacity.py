"""Offline capacity certificate for the specific execution rules of V23.

Full population, no model scores. Positive marginal sale increments, free
untradeable tails and no cash constraints. This upper bound is deliberately
unattainable. Each daily row applies to every possible carried state that
can be reached from the originally flat account on this historical path.
"""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_features import LOOKBACK, STEP, view
from research_launch_adaptive_verify import require
from research_launch_barrier_ceiling import (
    SCALE,
    Arc,
    capacities,
    ceilings,
    certificate,
    coarse,
    optimize,
)
from research_launch_barrier_study import TABLES
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_flow_history import calendar, panels
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_okx_source import active, sha
from research_launch_panel import safe_npz

TYPES = ("entry", "held", "asset")
COLUMNS = ("tick", "asset", "price", "limit")


def buckets(arcs, days):
    parts = [[] for _ in range(days)]
    for q in arcs:
        require(0 <= q.day < days, "arc outside history")
        parts[q.day].append(q)
    return parts


def audit(start, stop, arcs, prices):
    days = (stop - start) // DAY
    if not days or start + days * DAY != stop or len(prices) != days:
        raise ValueError("bad calendar")
    spent = 0
    results = []
    with localcontext() as ctx:
        ctx.prec = 256
        initial = Decimal(1000)
        needed = initial
        for day, group in enumerate(buckets(arcs, days)):
            cap = coarse(group)
            dual = certificate(group, prices[day])
            gain = min(cap, dual)
            spent += gain
            required = needed * Decimal(".05")
            needed += required
            results.append(
                {
                    "date": stamp(start + day * DAY)[:10],
                    "entered": sum(1 for q in group if not q.carry),
                    "carried": sum(1 for q in group if q.carry),
                    "coarse_micro": cap,
                    "dual_micro": dual,
                    "upper_cash": gain / SCALE,
                    "target_gain": float(required),
                    "below_50": int(gain < 50 * SCALE),
                    "excluded": int(gain < required * SCALE),
                    "upper_nav": 1000 + spent / SCALE,
                    "required_nav": float(needed),
                    "prefix_excluded": int(spent < (needed - initial) * SCALE),
                }
            )
    failures = [k["date"] for k in results if k["excluded"]]
    doc = {
        "days": days,
        "arcs": len(arcs),
        "upper_final": 1000 + spent / SCALE,
        "required_final": float(needed),
        "below_50": sum(k["below_50"] for k in results),
        "exclusions": len(failures),
        "first_failure": next(iter(failures), None),
        "prefix_exclusions": sum(k["prefix_excluded"] for k in results),
        "first_prefix_failure": next(
            (k["date"] for k in results if k["prefix_excluded"]), None
        ),
        "last_gain": results[-1]["upper_cash"],
        "last_target": results[-1]["target_gain"],
        "minimum_gain": min(k["upper_cash"] for k in results),
    }
    return results, doc


def price_rows(prices):
    return np.array(
        [
            (i, TYPES.index(kind), t, a, v)
            for i, table in enumerate(prices)
            for (kind, t, a), v in sorted(table.items())
        ],
        dtype=np.int64,
    ).reshape(-1, 5)


def record(arcs, ids, prices):
    arr = np.array(
        [
            (q.day, q.begin, q.end, q.asset, int(q.carry), q.gain, j)
            for q, j in zip(arcs, ids, strict=True)
        ],
        dtype=np.int64,
    ).reshape(-1, 7)
    return {"arcs": arr, "prices": price_rows(prices)}


def assemble(z, days):
    require(set(z) == {"arcs", "prices"} and days > 0, "unknown data")
    for field, n in (("arcs", 7), ("prices", 5)):
        x = z[field]
        require(
            x.ndim == 2 and x.shape[1] == n and x.dtype == np.int64, "wrong columns"
        )
    arcs = []
    ids = []
    prices: list[dict] = [{} for _ in range(days)]
    for raw in z["arcs"]:
        d, b, e, i, c, g, j = map(int, raw)
        require(0 <= d < days and c in (0, 1) and j >= 0, "bad arc")
        arcs.append(Arc(d, b, e, i, bool(c), g))
        ids.append(j)
    for raw in z["prices"]:
        d, k, t, i, v = map(int, raw)
        require(0 <= d < days and 0 <= k < len(TYPES) and v > 0, "bad resource")
        key = (TYPES[k], t, i)
        capacities(key)
        require(key not in prices[d], "duplicate price")
        prices[d][key] = v
    return arcs, prices, ids


def pinned(folder: Path, digest: str):
    raw = _read(_file(_root(folder, "summary.json")), 300000)
    require(sha(raw) == digest, "changed summary")
    doc = json.loads(raw, object_pairs_hook=_object)
    series = doc["series"]
    _, start, stop = calendar(series)
    require(
        doc["venue"] == "OKX spot"
        and doc["primary"] == "main"
        and doc["start"] == 1000.0
        and (doc["first"], doc["stop"]) == (stamp(start), stamp(stop))
        and set(doc["sha256"]) == TABLES,
        "wrong basis",
    )
    for k in ("days.csv", "forecasts.npz"):
        require(file_hash(_file(_root(folder, k))) == doc["sha256"][k], "changed " + k)
    data = unpack(folder / "forecasts.npz")
    require(tuple(data["names"]) == tuple(active()), "instrument order")
    return series, start, stop, {k: data[k] for k in COLUMNS}


def materialize(raw: Path, series, start, stop, z):
    names = tuple(active())
    data = np.empty((stop - start, len(names), 7), np.float64)
    clock = start
    count = 0
    grids = None
    hashes = {}
    for p in panels(raw, series):
        require(
            p.names == names
            and p.start == clock
            and (grids is None or grids == p.grids),
            "changed inventory",
        )
        grids = p.grids
        n = p.stop - p.start
        data[p.start - start : p.stop - start] = p.raw[-n:]
        for key, digest in p.packets.items():
            require(hashes.setdefault(key, digest) == digest, "history changed")
        for t in range(p.start, p.stop, STEP):
            j = t - p.stop + len(p.raw)
            q = view(t, names, p.raw[j - LOOKBACK : j])
            sl = slice(count, count + len(q.ids))
            require(
                np.all(z["tick"][sl] == t)
                and np.array_equal(z["asset"][sl], q.ids)
                and np.array_equal(z["price"][sl], q.price)
                and np.array_equal(z["limit"][sl], q.limit),
                "difference in eligible market",
            )
            count += len(q.ids)
        clock = p.stop
        del p
    if clock != stop or count != len(z["tick"]) or grids is None:
        raise ValueError("incomplete history")
    data.setflags(write=False)
    return data, grids, hashes


def generate(raw, series, start, stop, z):
    data, grids, hashes = materialize(raw, series, start, stop, z)
    arcs = []
    ids = []
    for j, (when, i, price, limit) in enumerate(
        zip(*(z[k] for k in COLUMNS), strict=True)
    ):
        t = int(when) - start
        q = ceilings(data[:, i], grids[i], t, float(price), float(limit), int(i))
        ids.extend([j] * len(q))
        arcs.extend(q)
    return arcs, ids, hashes


def check_accounts(folder, rows):
    notes = {}
    by_day = {r["date"]: r for r in rows}
    with (folder / "days.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = r["policy"]
            if k == "stress":
                continue
            expected = by_day[r["date"]]
            gap = expected["upper_cash"] - float(r["end"]) + float(r["start"])
            require(gap >= -1e-8, "observed gain above ceiling")
            account = notes.setdefault(k, {})
            require(r["date"] not in account, "duplicate account date")
            account[r["date"]] = gap
    require(
        set(notes) == {"main", "candles", "takers", "rank"}
        and all(len(a) == len(rows) for a in notes.values()),
        "missing day",
    )
    return {k: min(a.values()) for k, a in notes.items()}


def analyze(folder: Path, raw: Path, digest: str, dest: Path, check: bool):
    series, start, stop, z = pinned(folder, digest)
    days = (stop - start) // DAY
    out = _root(dest.parent, dest.name)
    if not check and out.exists() and any(out.iterdir()):
        raise ValueError("use fresh folder")
    print(series, "eligible", len(z["tick"]), flush=True)
    arcs, ids, proof = generate(raw, series, start, stop, z)
    print(series, "paths", len(arcs), flush=True)
    if check:
        file = _file(_root(out, "certificate.npz"))
        a, prices, j = assemble(unpack(file), days)
        require(a == arcs and j == ids, "wrong bound reconstruction")
        del a, j
    else:
        prices = [optimize(group) for group in buckets(arcs, days)]
        out.mkdir(exist_ok=True, parents=True)
        safe_npz(out / "certificate.npz", **record(arcs, ids, prices))
    rows, stats = audit(start, stop, arcs, prices)
    margins = check_accounts(folder, rows)
    if check:
        with _file(_root(out, "days.csv")).open(encoding="utf-8-sig") as csv_file:
            require(
                list(csv.DictReader(csv_file))
                == [{k: str(v) for k, v in x.items()} for x in rows],
                "changed day certificate",
            )
    else:
        write_rows(out / "days.csv", rows)
    doc = {
        "series": series,
        "source": digest,
        "packets": proof,
        "eligible": len(z["tick"]),
        "sha256": {k: file_hash(out / k) for k in ("certificate.npz", "days.csv")},
        "min_gap": margins,
        "statistics": stats,
    }
    if check:
        require(
            json.loads(
                _read(_file(_root(out, "summary.json")), 50000),
                object_pairs_hook=_object,
            )
            == doc,
            "changed summary",
        )
    else:
        _save(out / "summary.json", doc)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("digest")
    p.add_argument("output", type=Path)
    p.add_argument(
        "--check", action="store_true", help="replay every bound without a solver"
    )
    args = p.parse_args()
    print(analyze(args.results, args.raw, args.digest, args.output, args.check))


if __name__ == "__main__":
    main()
