"""Daily V18 offline protocol. Funds, signals and fills are all synthetic.

python research_launch_day_study.py I INPUT RESULTS
No internet access, credentials, bot imports or order API are needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import deque
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from research_launch_day_book import (
    FILL_COLUMNS,
    OBSERVED,
    ORDER_COLUMNS,
    STATUSES,
    Book,
    forecast_columns,
    next_block,
    stamp,
)
from research_launch_day_input import _root, _save, check, inventory, post, pre, stream
from research_launch_day_model import POLICIES, SLOTS, UPDATE, fit, training
from research_launch_day_source import DAY, SERIES, STEP, WARM, Series, origin
from research_launch_day_trade import BASE, settle
from research_launch_holdout_data import _file
from research_launch_panel import safe_npz


def replay(items, spec: Series, progress=None):
    start, stop = origin(spec.start), origin(spec.stop)
    expected = start - WARM * DAY
    books = {k: Book(k, start) for k in POLICIES}
    previous = deque(maxlen=WARM * SLOTS)
    blocks = []
    forecasts = []
    models = []
    model = None
    offset = 0
    for x, j in items:
        p = pre(x, j)
        if p.tick != expected or expected >= stop:
            raise ValueError("missing, extra or repeated time")
        if p.tick < start:
            path, _ = post(x, j, p, BASE)
            e = training(p, path, settle(path, p.offers(1000.0)))
        else:
            if (p.tick - start) % (UPDATE * STEP) == 0:
                model = fit(p.tick, previous)
                pins = [
                    hashlib.sha256(
                        (
                            m.model_to_string()
                            if hasattr(m, "model_to_string")
                            else str(m)
                        ).encode()
                    ).hexdigest()
                    for m in model.heads
                ]
                models.append(
                    {
                        "tick": p.tick,
                        **model.counts,
                        "correction": model.adjust.tolist(),
                        "model_sha256": pins,
                    }
                )
                if progress:
                    progress(p.tick, len(models))
            if model is None:
                raise ValueError("missing initial fit")
            e, report, rows = next_block(x, j, p, model, books, offset)
            blocks.append(report)
            forecasts.append(rows)
            offset += len(p.ids)
        previous.append(e)
        expected += STEP
    if (
        expected != stop
        or not blocks
        or len(blocks) != spec.days * SLOTS
        or not offset
        or model is None
        or any(z.next != stop for z in books.values())
    ):
        raise ValueError("incomplete replay")
    all_rows = {
        k: np.concatenate([a[k] for a in forecasts])
        for k in forecast_columns + OBSERVED
    }
    return books, blocks, all_rows, models


def days_table(spec: Series, books, blocks):
    if len(blocks) != spec.days * SLOTS or set(books) != set(POLICIES) or not blocks:
        raise ValueError("missing market blocks or accounts")
    first = origin(spec.start)
    days = []
    for k in POLICIES:
        curve = np.asarray(books[k].equity)
        if (
            len(curve) != spec.days * DAY + 1
            or curve[0] != 1000
            or not np.isfinite(curve).all()
            or (curve <= 0).any()
        ):
            raise ValueError("invalid daily accounting")
        dd = curve / np.maximum.accumulate(curve) - 1
        for i in range(spec.days):
            segment = curve[i * DAY : (i + 1) * DAY + 1]
            start, end = float(segment[0]), float(segment[-1])
            rows = blocks[i * SLOTS : (i + 1) * SLOTS]
            if any(r["tick"] != first + i * DAY + j * STEP for j, r in enumerate(rows)):
                raise ValueError("wrong block membership")
            movement = end / start - 1.0
            prefix = "stress_" if k == "stress" else ""
            out = {
                "policy": k,
                "date": (
                    date.fromisoformat(spec.start) + timedelta(days=i)
                ).isoformat(),
                "start": start,
                "end": end,
                "fraction": movement,
                "hit": int(end >= 1.05 * start),
                "fixed_50": int(end - start >= 50.0),
                "high_5m": float(segment.max() / start - 1),
                "low_5m": float(segment.min() / start - 1),
                "drawdown": float(dd[i * DAY : (i + 1) * DAY + 1].min()),
                "forecasts": sum(r["eligible"] for r in rows),
                "upper": math.prod(1 + r[prefix + "upper"] for r in rows) - 1,
                "wide": math.prod(1 + r[prefix + "wide"] for r in rows) - 1,
                "required_profit": 50.0 * 1.05**i,
            }
            for q in ("max_cash", "max_cash_wide", "max_cash_no_cost"):
                out[q] = math.fsum(r[prefix + q] for r in rows)
            for q in ("signals", "bought", "won", "written_off"):
                out[q] = sum(r[k + "_" + q] for r in rows)
            for q in ("spent", "gross", "fee", "drag", "pnl"):
                out[q] = math.fsum(r[k + "_" + q] for r in rows)
            if (
                abs(out["pnl"] - (end - start)) > 1e-7
                or abs(out["pnl"] - out["gross"] + out["fee"] + out["drag"]) > 1e-7
                or movement > out["upper"] + 1e-10
                or out["pnl"] > out["max_cash"] + 1e-7
            ):
                raise ArithmeticError("bad daily reconciliation")
            days.append(out)
    return days


def totals(daily):
    result = {}
    for mode in POLICIES:
        rows = [r for r in daily if r["policy"] == mode]
        if not rows:
            raise ValueError("cannot score an empty history")
        changes = np.asarray([r["fraction"] for r in rows])
        data = {
            "days": len(rows),
            "up": int((changes > 0).sum()),
            "flat": int((changes == 0).sum()),
            "down": int((changes < 0).sum()),
            "empty": sum(r["bought"] == 0 for r in rows),
            "hit": sum(r["hit"] for r in rows),
            "fixed_50": sum(r["fixed_50"] for r in rows),
            "touch": sum(r["high_5m"] >= 0.05 for r in rows),
            "best": float(changes.max()),
            "worst": float(changes.min()),
            "mean": float(changes.mean()),
            "median": float(np.median(changes)),
            "drawdown": min(r["drawdown"] for r in rows),
            "final": rows[-1]["end"],
            "total": rows[-1]["end"] / 1000 - 1,
        }
        for field in (
            "forecasts",
            "signals",
            "bought",
            "won",
            "written_off",
            "spent",
            "gross",
            "fee",
            "drag",
            "pnl",
        ):
            data[field] = sum(r[field] for r in rows)
        if not math.isclose(
            data["pnl"] + 1000, data["final"], rel_tol=1e-11, abs_tol=1e-7
        ):
            raise ArithmeticError("mismatched capital total")
        result[mode] = data
    return result


def write_rows(p: Path, rows, columns=None):
    with _file(p).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tuple(columns or rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def file_hash(file):
    with _file(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def study(key: str, root: Path, destination: Path):
    source = check(root, key)
    meta = inventory(root, key)
    spec = SERIES[key]
    dest = _root(destination, key)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("new results directory required")
    dest.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(dest).free < 340_000_000:
        raise RuntimeError("insufficient disk")

    def report(t, n):
        print(key, n, stamp(t), flush=True)

    def series():
        for x, j in stream(root, key):
            nonlocal names
            if names is None:
                names = x["names"]
            elif not np.array_equal(names, x["names"]):
                raise ValueError("symbol mapping changed")
            yield x, j

    names = None
    books, blocks, rows, models = replay(series(), spec, report)
    days = days_table(spec, books, blocks)
    summary = totals(days)
    write_rows(dest / "days.csv", days)
    write_rows(dest / "blocks.csv", blocks)
    write_rows(
        dest / "orders.csv",
        (r for k in POLICIES for r in books[k].orders),
        ORDER_COLUMNS,
    )
    write_rows(
        dest / "fills.csv", (r for k in POLICIES for r in books[k].fills), FILL_COLUMNS
    )
    _save(dest / "models.json", models)
    safe_npz(
        dest / "forecasts.npz",
        **rows,
        names=names,
        policies=np.asarray(POLICIES),
        statuses=np.asarray(STATUSES),
    )
    safe_npz(dest / "equity.npz", **{k: np.array(b.equity) for k, b in books.items()})
    checks = {name.name: file_hash(name) for name in sorted(dest.iterdir())}
    _save(
        dest / "summary.json",
        {
            "source": source,
            "first": spec.start,
            "stop": spec.stop,
            "currency": spec.quote,
            "policies": summary,
            "primary": "adjusted",
            "result_sha256": checks,
            "input_sha256": {
                k: record["sha256"] for k, record in meta["panels"].items()
            },
        },
    )
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("series", choices=tuple(SERIES))
    cli.add_argument("inputs", type=Path)
    cli.add_argument("destination", type=Path)
    a = cli.parse_args()
    print(json.dumps(study(a.series, a.inputs, a.destination), allow_nan=False))


if __name__ == "__main__":
    main()
