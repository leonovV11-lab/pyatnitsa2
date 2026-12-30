"""Post hoc liquidation of residues, without lending future proceeds to past trades.

This is an attribution. Original notional, fills, trade limit and attempts
stay unchanged. Unused quantities are grouped by symbol, sold as soon as a
later unrestricted candle allows, and their proceeds are kept segregated.
They never fund new purchases. A residual can outlive an entry slot.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash, write_rows
from research_launch_day_trade import BASE, HEAVY, Costs
from research_launch_holdout_data import _file
from research_launch_okx_book import POLICIES, agrees
from research_launch_okx_earlier import calendar, load
from research_launch_okx_fills import live, sell
from research_launch_okx_paths import load_history
from research_launch_okx_source import START, STOP, WARM


def recover(
    names, grids, raw, warm: int, stop: int, events, blocked, costs: Costs = BASE
):
    if (
        raw.shape[1:] != (len(names), 7)
        or len(grids) != len(names)
        or not warm < stop <= warm + len(raw)
    ):
        raise ValueError("bad historical residual calendar")
    idx = {name: i for i, name in enumerate(names)}
    grouped = defaultdict(list)
    avoid = set(blocked)
    removed = 0.0
    units = defaultdict(int)
    for r in events:
        k = r["symbol"].removesuffix("-USDT")
        end = int(r["end"])
        steps = int(r["steps"])
        if (
            r["status"] != "writeoff"
            or k not in idx
            or not warm < end <= stop
            or steps <= 0
            or not float(r["ref"]) > 0
            or float(r["cash"]) != 0.0
            or not agrees(
                float(r["writeoff"]), float(grids[idx[k]].lot * steps) * float(r["ref"])
            )
        ):
            raise ValueError("invalid residue")
        grouped[end].append((k, steps, float(r["ref"])))
        removed += float(r["writeoff"])
        units[k] += steps
    outstanding: dict[str, int] = {}
    last = {}
    sales = []
    for end in range(min(grouped, default=stop + 1), stop + 1):
        for k, n in list(outstanding.items()):
            i = idx[k]
            row = raw[end - warm - 1, i]
            if live(row):
                last[k] = (float(row[3]), end)
            if (end, k) in avoid or n < grids[i].minimum:
                continue
            result = sell(grids[i], n, row, costs)
            if not result.steps:
                continue
            if n == result.steps:
                del outstanding[k]
            else:
                outstanding[k] -= result.steps
            units[k] -= result.steps
            sales.append(
                {
                    "end": end,
                    "msk": stamp(end),
                    "symbol": k + "-USDT",
                    "steps": result.steps,
                    "qty": float(result.steps * grids[i].lot),
                    "price": result.price,
                    "cash": result.cash,
                    "fee": result.fee,
                    "impact": result.impact,
                }
            )
        # A writeoff at this close only becomes available in the next bar.
        for k, steps, price in grouped.get(end, ()):
            last[k] = (price, end)
            outstanding[k] = outstanding.get(k, 0) + steps
    if {k: n for k, n in units.items() if n} != outstanding:
        raise ArithmeticError("lost or reused inventory")
    left = []
    for k, n in sorted(outstanding.items()):
        g = grids[idx[k]]
        px, when = last[k]
        left.append(
            {
                "symbol": k + "-USDT",
                "steps": n,
                "qty": float(n * g.lot),
                "price": px,
                "mark": float(n * g.lot) * px,
                "sellable": n >= g.minimum,
                "asof": when,
            }
        )
    return (
        sales,
        left,
        {
            "count": len(events),
            "removed": removed,
            "parts": len(sales),
            "cash": math.fsum(r["cash"] for r in sales),
            "marked": math.fsum(r["mark"] for r in left),
            "positions": len(left),
            "subminimum": sum(not r["sellable"] for r in left),
        },
    )


def inspect(
    root: Path,
    receipt: Path,
    results: Path,
    out: Path,
    series: str = "O",
    history: Path | None = None,
):
    if series == "O":
        warm, start, stop = WARM, START, STOP
        names, grids, raw, ledger = load_history(root, receipt)
    elif series in ("A", "B") and history is not None:
        warm, start, stop = calendar(series)
        names, grids, raw, ledger = load(series, history, root, receipt)
    else:
        raise ValueError("missing series or earlier history")
    meta = _file(_root(results, "summary.json"))
    doc = json.loads(_read(meta, 200_000), object_pairs_hook=_object)
    for f in ("orders.csv", "fills.csv", "sources.json"):
        if file_hash(_root(results, f)) != doc["sha256"][f]:
            raise ValueError("changed ledger")
    if (
        doc["first"] != stamp(start)
        or doc["stop"] != stamp(stop)
        or json.loads(
            _read(_file(results / "sources.json"), 6_000_000), object_pairs_hook=_object
        )
        != ledger
    ):
        raise ValueError("changed source")

    def rows(f):
        body = _read(_file(_root(results, f)), 12_000_000)
        return list(csv.DictReader(io.StringIO(body.decode())))

    fills = rows("fills.csv")
    orders = rows("orders.csv")
    sales = []
    left = []
    summary = {}
    for k in POLICIES:
        c = HEAVY if k == "stress" else BASE
        booked = [r for r in fills if r["policy"] == k]
        avoid = {(int(r["end"]), r["symbol"][:-5]) for r in booked}
        avoid.update(
            (int(r["tick"]) + 1 + c.lag, r["symbol"][:-5])
            for r in orders
            if r["policy"] == k
        )
        events = [r for r in booked if r["status"] == "writeoff"]
        s, l, a = recover(names, grids, raw, warm, stop, events, avoid, c)
        initial = doc["accounts"][k]
        if not agrees(a["removed"], initial["writeoff"]) or not agrees(
            math.fsum(float(r["cash"]) for r in booked), initial["pnl"]
        ):
            raise ValueError("source cash mismatch")
        sales.extend({"policy": k, **r} for r in s)
        left.extend({"policy": k, **r} for r in l)
        summary[k] = {
            **a,
            "base": float(initial["final"]),
            "cash_total": float(initial["final"]) + a["cash"],
        }
        print(
            k,
            a["count"],
            a["removed"],
            a["cash"],
            a["marked"],
            summary[k]["cash_total"],
        )
    dest = _root(out.parent, out.name)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("use new destination")
    dest.mkdir(exist_ok=True, parents=True)
    for lbl, table in (("sales", sales), ("left", left)):
        write_rows(dest / (lbl + ".csv"), table, None if table else ("policy",))
    _save(
        dest / "summary.json",
        {
            "base": file_hash(meta),
            "series": series,
            "accounts": summary,
            "sha256": {f.name: file_hash(f) for f in dest.iterdir()},
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "receipt", "results", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--series", choices=("O", "A", "B"), default="O")
    p.add_argument("--history", type=Path)
    inspect(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
