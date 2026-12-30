"""Paired OKX historical execution study on immutable V24 raw candidates.

Forecasts and candles are pinned. Future close diagnostics are computed
after each segment, without access from the portfolio or ranking code.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_data import WARM_COUNT
from research_launch_adaptive_features import HOUR, STEP
from research_launch_adaptive_study import mean
from research_launch_adaptive_verify import require
from research_launch_barrier_study import LEDGERS
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_day_trade import BASE
from research_launch_flow_controls import at
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_okx_book import AMOUNT
from research_launch_okx_fills import purchase
from research_launch_okx_source import active, sha
from research_launch_panel import safe_npz
from research_launch_resilience_book import decisions, restrict, validate
from research_launch_resilience_history import SERIES as PLAN_SERIES
from research_launch_resilience_history import calendar, panels
from research_launch_resilience_study import TABLES
from research_launch_resting_book import ARMS, Resting, acquire
from research_launch_resting_tape import SERIES, limit, summarize, windows

GROUPS = {
    (True, True): "both",
    (True, False): "market_only",
    (False, True): "passive_only",
    (False, False): "neither",
}
EVIDENCE = (
    "tick",
    "asset",
    "symbol",
    "raw_rank",
    "covered",
    "status",
    "first",
    "bid",
    "below",
    "equal",
)
DIAGNOSTICS = (
    "tick",
    "asset",
    "symbol",
    "raw_rank",
    "group",
    "budget",
    "market",
    "strict",
    "market_price",
    "strict_price",
    "market_cash",
    "strict_cash",
    "market_capacity",
    "strict_capacity",
    "discount",
    "close",
    "after_1h",
    "after_6h",
)


def load_plan(folder: Path, series: str, pin: str):
    require(series in PLAN_SERIES, "unregistered period")
    _, start, stop = calendar(series)
    raw = _read(_file(_root(folder, "summary.json")), 200000)
    require(sha(raw) == pin, "wrong previous study")
    doc = json.loads(raw, object_pairs_hook=_object)
    names = tuple(active())
    require(
        (
            doc["venue"],
            doc["primary"],
            doc["series"],
            doc["pairs"],
            doc["start"],
            doc["first"],
            doc["stop"],
        )
        == ("OKX spot", "stable", series, len(names), AMOUNT, stamp(start), stamp(stop))
        and set(doc["sha256"]) == set(TABLES),
        "different previous market",
    )
    for k in TABLES:
        require(
            file_hash(_file(_root(folder, k))) == doc["sha256"][k], "changed input " + k
        )
    source = json.loads(
        _read(folder / "sources.json", 300000), object_pairs_hook=_object
    )
    require(source["series"] == series, "different quotes")
    preds = unpack(folder / "forecasts.npz")
    require(np.array_equal(preds["names"], names), "different symbol order")
    return (
        restrict(preds),
        source["segments"],
        doc["accounts"]["raw"],
        unpack(folder / "equity.npz")["raw"],
    )


def audit_order(key, grid, reference, cap, guard, row, fact):
    # Standardized amount for a paired diagnostic, independent of holdings.
    budget = min(100.0, float(cap))
    m = purchase(grid, reference, budget, guard, row, BASE)
    s = acquire("strict", grid, reference, budget, guard, row, fact)
    a, b = m.status == "bought", s.status == "bought"
    group = GROUPS[a, b] if fact.covered else "unknown"
    close = float(row[3])
    return {
        **key,
        "group": group,
        "budget": budget,
        "market": m.status,
        "strict": s.status,
        "market_price": m.price if a else None,
        "strict_price": s.price if b else None,
        "market_cash": -m.cash,
        "strict_cash": -s.cash,
        "market_capacity": m.capacity,
        "strict_capacity": s.capacity,
        "discount": 1.0 - s.price / m.price if a and b else None,
        "close": close if math.isfinite(close) and close > 0 else None,
        "after_1h": None,
        "after_6h": None,
    }


def resolve(rows, panel):
    # The first closing time in this panel is panel.start + 1. Only resolve
    # endpoints from the segment just finished, never a warm-up overlap.
    for row in rows:
        if row["close"] is None:
            continue
        for h in (1, 6):
            due = row["tick"] + 2 + h * HOUR
            if panel.start < due <= panel.stop:
                px = float(
                    panel.raw[WARM_COUNT + due - panel.start - 1, row["asset"], 3]
                )
                if math.isfinite(px) and px > 0:
                    row[f"after_{h}h"] = px / row["close"] - 1.0


def evaluate(start, stop, source, predictions, names, stream):
    z = restrict(predictions)
    validate(z, start, stop, len(names))
    books: dict[str, Resting] = {}
    evidence = []
    diagnostics = []
    cursor = start
    terms = None
    for p in source:
        require(
            p.names == names
            and p.start == cursor
            and cursor < p.stop <= stop
            and not (p.stop - cursor) % DAY
            and p.raw.shape == (WARM_COUNT + p.stop - cursor, len(names), 7),
            "invalid price panel",
        )
        if not books:
            terms = p.grids
            books = {k: Resting(k, names, terms, start, stop) for k in ARMS}
        require(p.grids == terms, "grid changed")
        for t in range(p.start, p.stop, STEP):
            q, sl = at(z, t, names)
            scores = decisions(z, "raw", sl)
            offset = t - p.start + WARM_COUNT
            frame = p.raw[offset : offset + STEP]
            facts = {}
            if t < stop - HOUR:
                for j in np.flatnonzero(scores["rank"]):
                    i, r = int(q.ids[j]), int(scores["rank"][j])
                    x = next(stream, None)
                    if x is None or x[:3] != (t, i, r):
                        raise ValueError("missing or unaligned tape window")
                    guard, bar = frame[0, i].copy(), frame[1, i].copy()
                    ref = float(q.price[j])
                    g = p.grids[i]
                    bid = limit(g, ref, guard)
                    f = summarize(t, x[3], x[4], bar, bid)
                    facts[i] = f
                    key = {
                        "tick": t,
                        "asset": i,
                        "symbol": names[i] + "-USDT",
                        "raw_rank": r,
                    }
                    evidence.append(
                        {
                            **key,
                            "covered": int(f.covered),
                            "status": f.status,
                            "first": str(f.first),
                            "bid": str(f.bid),
                            "below": str(f.below),
                            "equal": str(f.equal),
                        }
                    )
                    diagnostics.append(
                        audit_order(key, g, ref, q.limit[j], guard, bar, f)
                    )
            for book in books.values():
                book.step(q, {**scores, "evidence": facts}, frame)
        cursor = p.stop
        resolve(diagnostics, p)
        del p, frame
    require(
        cursor == stop and next(stream, None) is None, "excess tape or missing prices"
    )
    return books, evidence, diagnostics


def quality(books, evidence, diagnostics):
    groups = {}
    for k in (*GROUPS.values(), "unknown"):
        rows = [r for r in diagnostics if r["group"] == k]
        info: dict[str, float | None] = {"windows": len(rows)}
        for field in ("discount", "market_cash", "strict_cash", "after_1h", "after_6h"):
            x = [r[field] for r in rows if r[field] is not None]
            info[field + "_n"] = len(x)
            info[field] = mean(x)
        groups[k] = info
    return {
        "windows": len(evidence),
        "assets": len({x["asset"] for x in evidence}),
        "covered": sum(x["covered"] for x in evidence),
        "status": dict(Counter(x["status"] for x in evidence)),
        "groups": groups,
        "accounts": {
            k: {
                "days_up_50": sum(int(r["end"] - r["start"] >= 50.0) for r in b.days),
                "status": dict(Counter(r["status"] for r in b.orders)),
                "tiny": sum(int(r["reason"] == "tiny") for r in b.deals),
            }
            for k, b in books.items()
        },
    }


def export(out, series, prior, pin, books, evidence, diag):
    _, start, stop = calendar(series)
    out.mkdir(exist_ok=True, parents=True)
    for label in LEDGERS:
        rows = []
        for k, b in books.items():
            seq = b.inventory() if label == "inventory" else getattr(b, label)
            rows.extend({"policy": k, **r} for r in seq)
        write_rows(out / (label + ".csv"), rows, None if rows else ("policy",))
    write_rows(out / "evidence.csv", evidence, EVIDENCE)
    write_rows(out / "opportunities.csv", diag, DIAGNOSTICS)
    safe_npz(out / "equity.npz", **{k: np.asarray(b.curve) for k, b in books.items()})
    files = [k + ".csv" for k in (*LEDGERS, "evidence", "opportunities")] + [
        "equity.npz"
    ]
    doc = {
        "venue": "OKX spot",
        "series": series,
        "primary": "strict",
        "pairs": len(active()),
        "first": stamp(start),
        "stop": stamp(stop),
        "start": AMOUNT,
        "previous_sha256": prior,
        "tape_sha256": pin,
        "accounts": {k: b.summary() for k, b in books.items()},
        "quality": quality(books, evidence, diag),
        "sha256": {f: file_hash(out / f) for f in sorted(files)},
    }
    _save(out / "summary.json", doc)
    return doc


def run(
    series: str,
    history: Path,
    previous: Path,
    prior: str,
    tape: Path,
    pin: str,
    dest: Path,
):
    out = _root(dest.parent, dest.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use fresh study folder")
    _, start, stop = calendar(series)
    names = tuple(active())
    z, segments, account, curve = load_plan(previous, series, prior)

    def checked():
        for p, s in zip(panels(history, series), segments, strict=True):
            require(
                s
                == {
                    "start": stamp(p.start),
                    "stop": stamp(p.stop),
                    "packets": p.packets,
                },
                "different historical quotes",
            )
            yield p
            del p

    stream = windows(tape, pin, series, prior, z, names, stop)
    books, evidence, diag = evaluate(start, stop, checked(), z, names, stream)
    m = books["market"]
    require(
        m.summary() == account and np.array_equal(m.curve, curve),
        "non-reproducible market account",
    )
    return export(out, series, prior, pin, books, evidence, diag)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=SERIES)
    p.add_argument("history", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("prior")
    p.add_argument("tape", type=Path)
    p.add_argument("pin")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = run(a.series, a.history, a.previous, a.prior, a.tape, a.pin, a.output)
    print(a.series, doc["quality"]["status"])
    for k, r in doc["accounts"].items():
        print(k, r["orders"], r["bought"], r["final"], r["hit"], r["best"])


if __name__ == "__main__":
    main()
