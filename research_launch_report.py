"""Independent result-ledger verifier for the frozen weekly studies.

Run: python research_launch_report.py ROOT OUTPUT
Requires only the standard library and NumPy. This never fetches data, fits
models or imports the bot. ROOT uses the relative paths in groups().
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from math import fsum, isclose
from pathlib import Path

import numpy as np

BLOCK = 2016
START = date(2024, 12, 30)
METRICS = ("gross", "fees", "impact", "pnl")
PERIOD = {-105: "H", -43: "G", -29: "E", 0: "A", 52: "B", 100: "C", 103: "D"}


def groups():
    for suffix, code in (("first", "A"), ("second", "B")):
        yield "V6", code, suffix, "full"
        yield "V7", code, "rotation_" + suffix, "leader"
    for code, folder in (
        ("A", "combined_a"),
        ("B", "combined_b"),
        ("C", "extra8/result"),
        ("C", "expanded8/result"),
    ):
        yield "V8+" if folder.startswith("expanded") else "V8", code, folder, "all"
    for model, folder, spans in (
        ("V9", "confirm9", (0, 52, 100)),
        ("V10", "cash10", (0, 52, 100, 103)),
        ("V11", "recovery11", (-29, 0, 52, 100, 103)),
        ("V12", "horizon12", (0, 52, 100, 103)),
        ("V13", "capacity13", (0, 52, 100)),
        ("V14", "payoff14", (-43, 0, 52, 100)),
        ("V15", "clock15", (-43, 0, 52, 100)),
        ("V16", "selection16", (-105, 52, 100)),
        ("V17", "capture17", (-105, 52, 100)),
    ):
        for start in spans:
            code = "F" if model == "V12" and start == 103 else PERIOD[start]
            yield (
                model,
                code,
                f"{folder}/result_{start}",
                "gated" if model == "V9" else None,
            )


def same(x, y, label="amount"):
    if not isclose(float(x), float(y), rel_tol=1e-11, abs_tol=1e-7):
        raise ValueError(f"{label}: {x} vs {y}")


def sequences(curve, weeks):
    bars = weeks * BLOCK if weeks else 1728
    if (
        curve.shape != (1 + bars,)
        or curve[0] != 1000
        or not (np.isfinite(curve) & (curve > 0)).all()
    ):
        raise ValueError("invalid equity marks")
    edges = curve[::BLOCK] if weeks else curve[[0, -1]]
    r = edges[1:] / edges[:-1] - 1
    return {
        "weeks": weeks,
        "final": float(curve[-1]),
        "return": float(curve[-1] / 1000.0 - 1),
        "best": float(r.max()),
        "worst": float(r.min()),
        "mean": float(r.mean()),
        "median": float(np.median(r)),
        "drawdown": float(np.min(curve / np.maximum.accumulate(curve) - 1)),
        "flat_weeks": int(np.sum(r == 0)) if weeks else 0,
        "profitable_weeks": int(np.sum(r > 0)) if weeks else 0,
        "target_weeks": int(np.sum(edges[1:] >= 1.05 * edges[:-1])) if weeks else 0,
        "fixed_target_weeks": int(np.sum(np.diff(edges) >= 50)) if weeks else 0,
    }


def index(o):
    return str(o["asset"]), int(o["tick"])


def ledger(orders, trades, final):
    purchases = {}
    seen = set()
    for o in orders:
        key = index(o)
        if key in seen:
            raise ValueError("duplicate proposal")
        seen.add(key)
        if o["status"] == "bought":
            purchases[key] = o
    for t in trades:
        order = purchases.pop(index(t), None)
        if order is None:
            raise ValueError("sale without unpaired purchase")
        for k in ("budget", "cost", "units", "buy"):
            same(order[k], t[k], k)
        gross, fees, impact, pnl = (float(t[k]) for k in METRICS)
        if (
            not 0 < float(t["cost"]) <= float(t["budget"]) + 1e-7
            or min(fees, impact) < 0
        ):
            raise ValueError("invalid cost or expense")
        same(gross - fees - impact, pnl, "net proceeds")
        same(float(t["cost"]) * float(t["net"]), pnl, "return")
    if purchases:
        raise ValueError("unpaired purchases")
    totals = {k: fsum(float(t[k]) for t in trades) for k in METRICS}
    same(totals["pnl"] + 1000.0, final, "ending cash")
    return {
        **totals,
        "spent": fsum(float(t["cost"]) for t in trades),
        "signals": len(orders),
        "trades": len(trades),
        "winning_trades": sum(float(t["pnl"]) > 0 for t in trades),
    }


def partitions(path, allowed):
    rows = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["policy"] not in allowed:
                raise ValueError(f"unexpected policy in {path.name}")
            rows[r["policy"]].append(r)
    return rows


def slices(curve, details, first, weeks, orders, trades):
    size = BLOCK if weeks else 1728
    same(len(details), weeks or 1, "missing weeks")
    proposals = Counter(int(o["tick"]) // BLOCK for o in orders)
    buys = Counter(int(t["tick"]) // BLOCK for t in trades)
    for j, row in enumerate(details):
        a = j * size
        b = a + size
        monday = START + timedelta(weeks=first + j)
        if row["week"] != monday.isoformat():
            raise ValueError("missing or shifted week")
        begin, end = float(curve[a]), float(curve[b])
        same(begin, row["begin"])
        same(end, row["end"])
        same(float(row["cash"]) + float(row["marked"]), end)
        same(float(row["mark_change"]) + float(row["realized"]), end - begin)
        same(row["return"], end / begin - 1.0)
        same(row["fixed_return"], (end - begin) / 1000.0)
        same(proposals[first + j], row["signals"])
        same(buys[first + j], row["purchases"])
        part = curve[a : b + 1]
        same(row["drawdown"], np.min(part / np.maximum.accumulate(part) - 1))
        hit = bool(weeks and end >= 1.05 * begin)
        fixed = bool(weeks and end - begin >= 50)
        if str(hit) != row["reached"] or str(fixed) != row["fixed_reached"]:
            raise ValueError("misreported weekly success")
        yield {
            "week": row["week"],
            "days": 7 if weeks else 6,
            "begin": begin,
            "end": end,
            "return": end / begin - 1.0,
            "fixed_return": (end - begin) / 1000.0,
            "signals": int(row["signals"]),
            "purchases": int(row["purchases"]),
            "closed": int(row["closed"]),
            "mark_change": float(row["mark_change"]),
            "drawdown": float(row["drawdown"]),
            "reached": int(hit),
            "fixed_reached": int(fixed),
        }


def pieces(trades, fills):
    pending = {}
    signed = defaultdict(list)
    for r in fills:
        order = int(r["id"])
        side = r["side"]
        volume = float(r["units"])
        price = float(r["price"])
        if (
            not 0 < volume <= float(r["limit"]) + 1e-12
            or price < 0
            or side not in ("buy", "sell", "writeoff")
        ):
            raise ValueError("invalid partial quantity")
        units = round(volume * 1e8)
        value = volume * price * (-1.0015 * 1.002 if side == "buy" else 0.9985 * 0.998)
        same(value, r["amount"])
        signed[order].append(value)
        if side == "buy":
            if order in pending:
                raise ValueError("duplicate fill")
            pending[order] = units
        else:
            if (
                order not in pending
                or pending[order] < units
                or (side == "writeoff" and price)
            ):
                raise ValueError("oversold")
            pending[order] -= units
    if any(pending.values()) or set(signed) != {int(t["id"]) for t in trades}:
        raise ValueError("unreconciled partial executions")
    for r in trades:
        same(fsum(signed[int(r["id"])]), r["pnl"])


def inspect(folder, model, code, primary):
    summary = json.loads((folder / "summary.json").read_bytes())
    selected = primary or summary["primary"]
    start, stop = summary["first"], summary["stop"]
    n = stop - start if code != "D" else 0
    allowed = set(summary["accounts"])
    if selected not in allowed:
        raise ValueError("missing reference policy")
    records = partitions(folder / ("weeks.csv" if n else "partial.csv"), allowed)
    orders = partitions(folder / "orders.csv", allowed)
    trades = partitions(folder / "trades.csv", allowed)
    fills = (
        partitions(folder / "fills.csv", allowed)
        if model in ("V13", "V14", "V15", "V16", "V17")
        else None
    )
    with np.load(folder / "equity.npz", allow_pickle=False) as panels:
        if set(panels.files) != allowed:
            raise ValueError("missing curve")
        for policy, record in summary["accounts"].items():
            curve = panels[policy]
            totals = sequences(curve, n)
            actual = trades[policy]
            totals.update(ledger(orders[policy], actual, totals["final"]))
            if fills is not None:
                pieces(actual, fills[policy])
                totals.update(
                    {
                        "partial": sum(r["partial"] == "True" for r in actual),
                        "writeoffs": sum(float(r["unsold"]) > 0 for r in actual),
                        "residual_mark": fsum(
                            float(r["residual_mark"]) for r in actual
                        ),
                    }
                )
            for name, value in totals.items():
                if name != "spent" or name in record:
                    same(record[name], value, f"{policy}/{name}")
            items = list(
                slices(curve, records[policy], start, n, orders[policy], actual)
            )
            if n:
                same(record["empty_weeks"], sum(r["purchases"] == 0 for r in items))
            label = {
                "version": model,
                "period": code,
                "policy": policy,
                "primary": int(policy == selected),
            }
            yield (
                {
                    **label,
                    **totals,
                    "marks": len(curve),
                    "return_without_first_week": float(curve[-1] / curve[BLOCK] - 1.0)
                    if n > 1
                    else "",
                    "hits_without_first_week": sum(i["reached"] for i in items[1:])
                    if n > 1
                    else "",
                    "empty_weeks": record["empty_weeks"],
                    "peak_slots": record["peak_slots"],
                    "exposure": record["mean_exposure"],
                },
                [{**label, **r} for r in items],
            )


def save(path, rows):
    columns = list(dict.fromkeys(k for item in rows for k in item))
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: format(v, ".12g") if isinstance(v, float) else v
                    for k, v in row.items()
                }
            )


def report(root, out):
    accounts = []
    detail = []
    for model, code, rel, primary in groups():
        for record, rows in inspect(root / rel, model, code, primary):
            accounts.append(record)
            if record["primary"]:
                detail.extend(rows)
        print(model, code, "verified", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, values in (("cases", accounts), ("weeks", detail)):
        path = out / f"launch_{name}.csv"
        save(path, values)
        print(path.name, len(values), hashlib.sha256(path.read_bytes()).hexdigest())
    print("accounts", len(accounts), "marks", sum(a["marks"] for a in accounts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    report(args.root, args.out)
