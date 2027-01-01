"""Independent 1,000 USDT daily replays of the sealed V33 impulse stream.

The simulated portfolios use only the previous 24 hours and fixed rules.
The opportunity calculation reads future prices only after the four ledgers
have closed. All dates, decisions, rejections and unliquidated losses remain.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_fixed_limits import POLICIES, frontier, quartile, screen
from research_launch_holdout_data import _file
from research_launch_panel import safe_npz
from research_launch_reclaim_study import inputs
from research_launch_reclaim_watch import DECISIONS
from research_launch_strength_study import DATES
from research_launch_strength_study import stream as raw_steps
from research_launch_timeout_study import blocks
from research_launch_universe_book import FUNDS, Book, metrics
from research_launch_universe_data import ACTIVE, read_json, read_seal
from research_launch_universe_features import DAY, HOUR

SERIES = ("past", "year", "test")
FILES = ("days", "orders", "fills", "deals", "signals", "ceiling")
HEAD = (
    "date",
    "tick",
    "symbol",
    "reference",
    "hour",
    "quartile",
    "policy",
    "allowed_hour",
    "max_status",
    "max_steps",
    "upper",
    "loose",
    "status",
    "order",
)


@dataclass(frozen=True)
class Alert:
    tick: int
    idx: int
    reference: float
    hour: float


def alerts(path, seal, series, pin, year_sha, start, stop, names):
    doc = read_json(_root(path, "summary.json"), seal)
    q = doc["quality"]
    table = _root(path, "decisions.csv")
    require(
        doc["study"] == "timeout"
        and doc["previous_sha256"] == pin
        and doc["first_tick"] == start
        and doc["stop_tick"] == stop
        and doc["pairs"] == len(names)
        and q["series"] == series
        and q.get("year_sha256") == year_sha
        and q["slices"] == stop - start
        and file_hash(table) == doc["sha256"]["decisions.csv"],
        "wrong period, source or decisions",
    )
    idx = {name: i for i, name in enumerate(names)}
    result: dict[int, list[Alert]] = defaultdict(list)
    last: dict[int, int] = {}
    count = other = 0
    previous = start
    with _file(table).open(encoding="utf-8", newline="") as fh:
        rows = csv.DictReader(fh)
        require(tuple(rows.fieldnames or ()) == DECISIONS, "decision schema")
        for r in rows:
            t = int(r["tick"])
            require(previous <= t < stop and r["symbol"] in idx, "decision order")
            previous = t
            if r["kind"] == "reclaim":
                other += 1
                continue
            i = idx[r["symbol"]]
            rank = int(r["rank"])
            ref, hour = float(r["reference"]), float(r["hour"])
            require(
                r["kind"] == "immediate"
                and int(r["origin"]) == t
                and rank == len(result[t]) + 1
                and rank <= 2
                and (i not in last or t - last[i] >= 6 * HOUR)
                and min(ref, hour) > 0
                and math.isfinite(ref + hour),
                "corrupt alert",
            )
            result[t].append(Alert(t, i, ref, hour))
            count += 1
            last[i] = t
    require(count == q["immediate"] and other == q["reclaim"], "incomplete decisions")
    return dict(result)


def offer(t, start, names, history, event, books):
    i = event.idx
    require(
        t == event.tick
        and 0 <= i < len(names)
        and history.shape == (DAY, 6)
        and float(history[-1, 3]) == event.reference
        and math.fsum(history[-HOUR:, 5]) == event.hour,
        "mismatched decision context",
    )
    level = quartile(history[:, 5])
    rows = []
    for key, book in books.items():
        hour, reason = screen(key, t - start, event.hour, level)
        number = -1
        if not reason:
            before = len(book.orders)
            book.request(t, i, event.reference, hour)
            if len(book.orders) == before:
                reason = "skipped"
            else:
                number = before
        rows.append(
            {
                "date": stamp(start)[:10],
                "tick": t,
                "symbol": names[i],
                "reference": event.reference,
                "hour": event.hour,
                "quartile": level,
                "policy": key,
                "allowed_hour": hour,
                "status": reason,
                "order": number,
            }
        )
    return rows


def explain(records, books, x, start, names):
    """Can a forecaster with perfect exits meet the goal on these offers?"""
    idx = {name: i for i, name in enumerate(names)}
    cache = {}
    profits = {k: {d["order"]: d["pnl"] for d in b.deals} for k, b in books.items()}
    for r in records:
        key = r["policy"]
        pos = r["tick"] - start
        if r["status"] in ("late", "small"):
            result = (r["status"], 0, 0.0, 0.0)
        else:
            i = idx[r["symbol"]]
            code = (pos, i, r["allowed_hour"])
            if code not in cache:
                cache[code] = frontier(
                    x[DAY + pos :, i], r["reference"], r["allowed_hour"]
                )
            result = cache[code]
        r.update(
            zip(("max_status", "max_steps", "upper", "loose"), result, strict=True)
        )
        j = r["order"]
        if j >= 0:
            order = books[key].orders[j]
            r["status"] = order["status"]
            require(
                r["status"] != "pending"
                and order["steps"] <= r["max_steps"]
                and profits[key].get(j, 0.0) <= r["upper"]
                and (j in profits[key]) == (r["status"] == "bought"),
                "ledger exceeds opportunity",
            )


def daily(start, names, x, requests):
    require(x.shape == (2 * DAY, len(names), 6), "wrong daily tape")
    books = {
        k: Book(
            "timeout", "protect", names, start, start + DAY, decimal_thresholds=True
        )
        for k in POLICIES
    }
    records = []
    for j in range(DAY):
        t = start + j
        for event in requests.get(t, ()):
            records.extend(
                offer(t, start, names, x[j : j + DAY, event.idx], event, books)
            )
        for b in books.values():
            b.advance(t, x[j + DAY])
    for b in books.values():
        b.summary()
    explain(records, books, x, start, names)
    return books, records


def market(stream, start, stop, names):
    clock = start
    tail = None
    for t, n, x in stream:
        require(
            t == clock
            and n > 0
            and n % DAY == 0
            and t + n <= stop
            and x.ndim == 3
            and x.shape[1:] == (len(names), 6)
            and len(x) >= n + DAY,
            "wrong daily partition",
        )
        if tail is not None:
            require(
                np.array_equal(tail, x[:DAY], equal_nan=True), "inconsistent warm-up"
            )
        for i in range(0, n, DAY):
            yield clock, x[i : i + 2 * DAY]
            clock += DAY
        tail = x[n : n + DAY].copy()
        del x
    require(clock == stop, "missing days")


def account(days, caps, written):
    changes = [r["fraction"] for r in days]
    stats = metrics(days)
    for field in ("orders", "bought", "won", "closed", "skipped"):
        stats[field] = sum(r[field] for r in days)
    for field in ("fee", "impact", "dust", "gross"):
        stats[field] = math.fsum(r[field] for r in days)
    net = math.fsum(r["end"] - r["start"] for r in days)
    stats.update(
        net=net,
        mean=statistics.fmean(changes),
        median=statistics.median(changes),
        drawdown=min(r["drawdown"] for r in days),
        writeoffs=written,
        upper_excluded=sum(r["upper"] < 50 for r in caps),
        loose_excluded=sum(r["loose"] < 50 for r in caps),
    )
    require(
        abs(net - stats["gross"] + stats["fee"] + stats["impact"] + stats["dust"])
        < 1e-6
        and len(days) == len(caps) == stats["days"]
        and stats["hit"] == stats["days_up_50"]
        and stats["hit"] + stats["upper_excluded"] <= stats["days"],
        "bad aggregate",
    )
    return stats


def simulate(
    path, series, names, start, stop, stream, decisions, pin, timeout_sha, year_sha
):
    out = _root(path.parent, path.name)
    require(
        series in SERIES
        and stop > start
        and (stop - start) % DAY == 0
        and (not out.exists() or not any(out.iterdir())),
        "new output required",
    )
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    curves = {k: [] for k in POLICIES}
    days = {k: [] for k in POLICIES}
    caps = {k: [] for k in POLICIES}
    written: dict[str, int] = dict.fromkeys(POLICIES, 0)
    with ExitStack() as stack:
        writers = {}

        def dump(filename, rows, header=None):
            if filename not in writers:
                if not rows and not header:
                    return
                f = stack.enter_context(
                    _file(out / (filename + ".csv")).open(
                        "x", newline="", encoding="utf-8"
                    )
                )
                writers[filename] = csv.DictWriter(
                    f, fieldnames=header or tuple(rows[0]), lineterminator="\n"
                )
                writers[filename].writeheader()
            writers[filename].writerows(rows)

        for t, x in market(stream, start, stop, names):
            books, recs = daily(t, names, x, decisions)
            dump("signals", recs, HEAD)
            count += len(recs)
            for k, b in books.items():
                today = b.days[0]
                day = today["date"]
                days[k].append(today)
                written[k] += b.zeroed
                curves[k].append(b.curve)
                dump("days", [{"policy": k, **today}])
                for name in ("orders", "deals", "fills"):
                    dump(
                        name,
                        [{"policy": k, "date": day, **r} for r in getattr(b, name)],
                    )
                active = [r for r in recs if r["policy"] == k]
                upper = math.fsum(r["upper"] for r in active)
                loose = math.fsum(r["loose"] for r in active)
                pnl = today["end"] - today["start"]
                require(
                    today["start"] == FUNDS
                    and today["mark"] == 0
                    and pnl <= upper <= loose,
                    "invalid daily ceiling",
                )
                limit = {
                    "policy": k,
                    "date": day,
                    "signals": len(active),
                    "pnl": pnl,
                    "upper": upper,
                    "loose": loose,
                    "excluded": int(upper < 50),
                    "loose_excluded": int(loose < 50),
                }
                caps[k].append(limit)
                dump("ceiling", [limit])
        for name in FILES:
            if name not in writers:
                dump(name, [], ("policy", "date"))
    total = sum(len(v) for v in decisions.values())
    require(count == total * len(POLICIES), "missed decisions")
    safe_npz(out / "equity.npz", **{k: np.array(v) for k, v in curves.items()})
    files = [k + ".csv" for k in FILES] + ["equity.npz"]
    q = {
        "series": series,
        "slices": stop - start,
        "immediate": total,
        "timeout_sha256": timeout_sha,
    }
    if year_sha is not None:
        q["year_sha256"] = year_sha
    result = {
        "study": "fixed",
        "venue": "OKX spot",
        "start": FUNDS,
        "primary": "ready",
        "first_tick": start,
        "stop_tick": stop,
        "first": stamp(start),
        "stop": stamp(stop),
        "pairs": len(names),
        "previous_sha256": pin,
        "quality": q,
        "accounts": {k: account(days[k], caps[k], written[k]) for k in POLICIES},
        "sha256": {f: file_hash(out / f) for f in files},
    }
    _save(out / "summary.json", result)
    return result


def run(series, root, pin, source, timeout_sha, output, year=None, year_sha=None):
    if series == "past":
        doc = read_seal(root, pin, "past")
        require(
            doc.get("aggregation") == ACTIVE and year is None and year_sha is None,
            "expected an active past archive only",
        )
        names = tuple(doc["active"])
        a, b = DATES["past"]
        stream = blocks(a, b, raw_steps(root, doc, series, names, a - DAY, b))
    else:
        require(series in ("year", "test"), "full days only")
        names, a, b, stream = inputs(
            series, root, pin, year, year_sha, active_only=True
        )
    data = alerts(source, timeout_sha, series, pin, year_sha, a, b, names)
    return simulate(
        output, series, names, a, b, stream, data, pin, timeout_sha, year_sha
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=SERIES)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("source", type=Path, help="V33 output for this exact series")
    p.add_argument("timeout_sha")
    p.add_argument("output", type=Path)
    p.add_argument("--year", type=Path)
    p.add_argument("--year-sha")
    doc = run(**vars(p.parse_args()))
    for policy, info in doc["accounts"].items():
        print(
            policy,
            *(
                info[k]
                for k in (
                    "orders",
                    "bought",
                    "won",
                    "hit",
                    "mean",
                    "worst",
                    "upper_excluded",
                    "loose_excluded",
                    "writeoffs",
                )
            ),
        )


if __name__ == "__main__":
    main()
