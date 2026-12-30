"""Second, offline execution pass for two predeclared OKX spot accounts.

Use the same decisions in their original order, recalculate reservations from
the new account, and charge each one-minute child fill. Never use the price
or volume of a future bar to pick a name.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_day_trade import BASE
from research_launch_holdout_data import _file
from research_launch_okx_book import AMOUNT, agrees
from research_launch_okx_capture import ENDPOINT, name
from research_launch_okx_fills import HORIZON, SELL_FROM, Grid, live, purchase, sell
from research_launch_okx_minutes import (
    BOOKS,
    close_tick,
    filename,
    request_for,
    unroll,
    windows,
)
from research_launch_okx_source import (
    MAX_BODY,
    MAX_PACKED,
    START,
    STOP,
    WARM,
    active,
    decode,
    sha,
)


def aggregate(rows: np.ndarray):
    if rows.shape != (5, 7) or not np.isfinite(rows).all():
        raise ValueError("five completed minutes required")
    x = rows[rows[:, 6] > 0]
    if not len(x):
        return np.array([rows[-1, 3]] * 4 + [0.0, 0.0, 0.0])
    return np.array(
        [
            x[0, 0],
            x[:, 1].max(),
            x[:, 2].min(),
            x[-1, 3],
            math.fsum(x[:, 4]),
            math.fsum(x[:, 5]),
            1.0,
        ]
    )


def meets(expected, minutes):
    actual = aggregate(minutes)
    return bool(
        np.array_equal(actual[:4], expected[:4])
        and np.all(
            np.abs(expected[4:6] - actual[4:6]) <= 1e-8 + np.spacing(actual[4:6]) * 8
        )
        and actual[6] == expected[6]
    )


def trade(g: Grid, ref: float, budget: float, start: np.ndarray, end: np.ndarray):
    if (
        start.shape != (10, 7)
        or end.shape != (30, 7)
        or not np.isfinite(start).all()
        or not np.isfinite(end).all()
    ):
        raise ValueError("need complete entry and exit history")
    guard = aggregate(start[:5])
    entries = []
    left = 0
    cost = 0.0
    for n, bar in enumerate(start[5:], 5):
        cash = budget - cost
        if cash < BASE.minimum:
            break
        f = purchase(g, ref, cash, guard, bar, BASE)
        if f.steps:
            entries.append({"minute": n, **asdict(f)})
            cost -= f.cash
            left += f.steps
    if cost > budget + 1e-8:
        raise ArithmeticError("purchase beyond reservation")
    buys = len(entries)
    last = ref
    for r in start[5:]:
        if live(r):
            last = float(r[3])
    for n, bar in enumerate(end, 330):
        if left == 0:
            break
        if live(bar):
            last = float(bar[3])
        f = sell(g, left, bar, BASE)
        if f.steps:
            left -= f.steps
            entries.append({"minute": n, **asdict(f)})
    loss = float(g.lot * left) * last

    def total(key):
        return math.fsum(e[key] for e in entries)

    pnl = total("cash")
    gross = total("gross") + loss
    if not agrees(pnl, gross - total("impact") - total("fee") - total("dust") - loss):
        raise ArithmeticError("unbalanced minute costs")
    return {
        "spent": cost,
        "buys": buys,
        "bought": int(buys > 0),
        "sales": len(entries) - buys,
        "gross": gross,
        "impact": total("impact"),
        "fee": total("fee"),
        "dust": total("dust"),
        "writeoff": loss,
        "unfilled_steps": left,
        "pnl": pnl,
        "won": int(pnl > 0),
    }, entries


def summarize(policy, jobs, data):
    selected = [j for j in jobs if j["policy"] == policy]
    booked = []
    days = []
    fills = []
    cash = AMOUNT
    for day in range(START, STOP, DAY):
        prior = cash
        first = len(booked)
        for tick in range(day, day + DAY, HORIZON):
            balance = cash
            used = 0.0
            for j in selected:
                if int(j["tick"]) != tick:
                    continue
                coin = j["symbol"].removesuffix("-USDT")
                past, a, b, g = data[tick, coin]
                price = float(past[-1, 3])
                hour = float(past[:, 5].sum())
                if (
                    past.shape != (12, 7)
                    or not math.isfinite(hour)
                    or price != float(j["reference"])
                    or not agrees(hour, float(j["hour"]))
                ):
                    raise ValueError("order does not match pre-decision tape")
                reserve = min(balance * 0.1, hour * 0.001)
                val, events = trade(g, price, reserve, a, b)
                used += reserve
                ident = {
                    "policy": policy,
                    "tick": tick,
                    "msk": stamp(tick),
                    "symbol": j["symbol"],
                    "order": int(j["order"]),
                }
                booked.append({**ident, "balance": balance, "reserve": reserve, **val})
                fills.extend({**ident, **e} for e in events)
                cash += val["pnl"]
            if used > 0.9 * balance + 1e-8 or cash < 0:
                raise ArithmeticError("reused capital")
        part = booked[first:]
        frac = cash / prior - 1
        days.append(
            {
                "policy": policy,
                "date": stamp(day)[:10],
                "start": prior,
                "end": cash,
                "fraction": frac,
                "hit": int(frac >= 0.05),
                "orders": len(part),
                "bought": sum(x["bought"] for x in part),
                "won": sum(x["won"] for x in part),
            }
        )
    if len(booked) != len(selected) or not agrees(
        cash - AMOUNT, math.fsum(r["cash"] for r in fills)
    ):
        raise ArithmeticError("partial decisions or cash flow drift")
    summary = {
        "orders": len(booked),
        "final": cash,
        "total": cash / AMOUNT - 1,
        "hit": sum(r["hit"] for r in days),
        "empty": sum(r["bought"] == 0 for r in days),
        "up": sum(r["fraction"] > 0 for r in days),
        "best": max(r["fraction"] for r in days),
        "worst": min(r["fraction"] for r in days),
    }
    for k in (
        "bought",
        "buys",
        "sales",
        "won",
        "spent",
        "fee",
        "impact",
        "writeoff",
        "dust",
        "gross",
        "pnl",
    ):
        summary[k] = sum(x[k] for x in booked)
    return summary, booked, days, fills


def load(base: Path, raw: Path, pages: Path, index: Path):
    meta = json.loads(
        _read(_file(_root(base, "summary.json")), 300_000), object_pairs_hook=_object
    )
    jobs = windows(base)
    receipt = json.loads(
        _read(_file(_root(index.parent, index.name)), 2_000_000),
        object_pairs_hook=_object,
    )
    if receipt["endpoint"] != ENDPOINT or len(receipt["pages"]) != 2 * len(jobs):
        raise ValueError("unexpected minute inventory")
    if file_hash(_root(base, "sources.json")) != meta["sha256"]["sources.json"]:
        raise ValueError("changed source receipt")
    sources = json.loads(
        _read(_file(base / "sources.json"), 3_000_000), object_pairs_hook=_object
    )
    items = active()
    histories = {}
    rows = {}
    counts = {
        "windows": len(jobs),
        "pages": 0,
        "minutes": 0,
        "aggregates": 0,
        "inactive": 0,
        "max_volume_delta": 0.0,
        "max_turnover_delta": 0.0,
    }
    for j, (tick, k) in enumerate(jobs):
        i = items[k]
        if k not in histories:
            blob = _read(_file(_root(raw, name(i))), MAX_PACKED)
            slots, quotes, info = decode(i, blob)
            if info != sources["market"][i.symbol]:
                raise ValueError("changed history")
            hist = np.full((STOP - WARM, 7), np.nan)
            hist[slots] = quotes[:, :7]
            histories[k] = hist
        hist = histories[k]
        split = []
        for offset, n in enumerate((10, 30)):
            key = filename(i, tick, n)
            entry = receipt["pages"][2 * j + offset]
            body = _read(_file(_root(pages, key)), MAX_BODY)
            if entry != {
                "page": key,
                "params": request_for(i, tick, n),
                "sha256": sha(body),
                "tick": tick,
            }:
                raise ValueError("changed minute page")
            z = unroll(body, close_tick(tick, n), n)
            split.append(z)
            counts["pages"] += 1
            counts["minutes"] += n
            x = tick - WARM + (SELL_FROM if offset else 0)
            for m, block in enumerate(z.reshape(-1, 5, 7)):
                ref = hist[x + m]
                same = aggregate(block)
                if not meets(ref, block):
                    raise ValueError(f"mismatched 5m history {key} {m}")
                counts["aggregates"] += 1
                counts["inactive"] += int(not live(ref))
                for col, field in ((4, "max_volume_delta"), (5, "max_turnover_delta")):
                    counts[field] = max(counts[field], abs(float(ref[col] - same[col])))
        u = tick - WARM
        rows[tick, k] = (hist[u - 12 : u].copy(), *split, Grid.from_item(i))
    b = _read(_file(_root(base, "orders.csv")), 2_000_000)
    if sha(b) != meta["sha256"]["orders.csv"]:
        raise ValueError("changed decisions")
    return list(csv.DictReader(io.StringIO(b.decode()))), rows, counts


def replay(base: Path, raw: Path, pages: Path, index: Path, out: Path):
    decisions, rows, checked = load(base, raw, pages, index)
    accounts = {}
    tables: dict[str, list] = {"orders": [], "days": [], "fills": []}
    for k in BOOKS:
        report, orders, days, fills = summarize(k, decisions, rows)
        accounts[k] = report
        tables["orders"].extend(orders)
        tables["days"].extend(days)
        tables["fills"].extend(fills)
        print(k, report)
    target = _root(out.parent, out.name)
    if target.exists() and any(target.iterdir()):
        raise ValueError("new output required")
    target.mkdir(parents=True, exist_ok=True)
    for key, data in tables.items():
        write_rows(target / (key + ".csv"), data, None if data else ("policy",))
    log = {
        "base": file_hash(base / "summary.json"),
        "index": file_hash(index),
        "checks": checked,
        "accounts": accounts,
        "sha256": {e.name: file_hash(e) for e in target.iterdir()},
    }
    _save(target / "summary.json", log)
    print("checks", checked)
    return log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "raw", "pages", "index", "out"):
        p.add_argument(k, type=Path)
    replay(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
