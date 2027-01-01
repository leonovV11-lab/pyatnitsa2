"""V35. Frozen historical OKX response to BTC. Offline virtual ledgers only."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_holdout_data import _file
from research_launch_lag_features import CUTS, FIELDS, KINDS, Selection, scan
from research_launch_lag_source import DATES, SOURCES, inputs
from research_launch_panel import safe_npz
from research_launch_universe_book import FUNDS, Book, metrics
from research_launch_universe_cash import LAG, traded
from research_launch_universe_features import DAY, HOUR

LEDGER = ("orders", "fills", "deals")
TABLES = (*LEDGER, "days", "cuts", "decisions", "outcomes")
LABELS = ("tick", "kind", "rank", "symbol", "due", "close", "change")


@dataclass(frozen=True)
class Experiment:
    name: str
    periods: tuple[str, ...]
    policies: tuple[str, ...]
    kinds: tuple[str, ...]
    horizon: int
    cuts: tuple[str, ...]
    fields: tuple[str, ...]
    engine: Callable
    scanner: Callable


def outcomes(rows, start, x, idx, horizon=HOUR):
    # Descriptive reference-to-close changes, never fed back to the strategy.
    observed = []
    for r in rows:
        t = r["tick"]
        j = t - start + DAY + horizon - 1
        require(DAY <= j < 2 * DAY, "missing hour")
        bar = x[j, idx[r["symbol"]]]
        price = float(bar[3]) if traded(bar) else None
        observed.append(
            {
                "tick": t,
                "kind": r["kind"],
                "rank": r["rank"],
                "symbol": r["symbol"],
                "due": t + horizon,
                "close": price,
                "change": None if price is None else price / r["reference"] - 1,
            }
        )
    return observed


def independent(days, written):
    results = metrics(days)
    for k in ("orders", "bought", "won", "closed", "skipped"):
        results[k] = sum(d[k] for d in days)
    for k in ("fee", "impact", "dust", "gross"):
        results[k] = math.fsum(d[k] for d in days)
    changes = [d["fraction"] for d in days]
    net = math.fsum(d["end"] - FUNDS for d in days)
    require(
        results["hit"] == results["days_up_50"]
        and results["days"] == len(days)
        and abs(
            net
            - results["gross"]
            + results["fee"]
            + results["impact"]
            + results["dust"]
        )
        < 1e-6,
        "bad daily aggregate",
    )
    results.update(
        net=net,
        mean=statistics.fmean(changes),
        median=statistics.median(changes),
        writeoffs=written,
        drawdown=min(d["drawdown"] for d in days),
    )
    return results


def advance(t, books, requests, idx, current, kinds=KINDS):
    for r in requests:
        require(t == r["tick"], "early or late decision")
        if r["kind"] == kinds[0]:
            keys = (kinds[0], "zero", "stress", "late", "rolling")
        else:
            require(r["kind"] in kinds[1:], "unknown control")
            keys = (r["kind"],)
        for k in keys:
            books[k].request(
                t, idx[r["symbol"]], r["reference"], min(r["hour"], r["quartile"])
            )
    for b in books.values():
        b.advance(t, current)


def simulate(path, series, names, start, stop, stream, pins):
    rules = Experiment(
        "lag", tuple(DATES), tuple(LAG), KINDS, HOUR, CUTS, FIELDS, Selection, scan
    )
    return replay(path, series, names, start, stop, stream, pins, rules)


def replay(path, series, names, start, stop, stream, pins, rules: Experiment):
    """Run the same chronological accounting for each registered classifier."""
    core = rules.kinds[0]
    require(
        set(rules.kinds).isdisjoint(("zero", "late", "stress", "rolling"))
        and set(rules.policies)
        == set(rules.kinds) | {"zero", "late", "stress", "rolling"},
        "inconsistent accounts",
    )
    out = _root(path.parent, path.name)
    require(
        series in rules.periods
        and start < stop
        and (stop - start) % DAY == 0
        and (not out.exists() or not any(out.iterdir())),
        "new output and full days required",
    )
    out.mkdir(parents=True, exist_ok=True)
    strategy = rules.engine(names)
    idx = {s: i for i, s in enumerate(names)}
    rolling = Book(rules.name, "rolling", names, start, stop)
    when = {k: [] for k in rules.policies}
    curves = {k: [] for k in rules.policies}
    written = dict.fromkeys(rules.policies, 0)
    count = dict.fromkeys(rules.kinds, 0)
    seen = dict.fromkeys(rules.kinds, 0)
    positive = dict.fromkeys(rules.kinds, 0)
    wide = peak = alt = 0
    clock = start
    tail = None
    with ExitStack() as stack:
        writers = {}

        def dump(name, records, header=None):
            if name not in writers:
                if not records and not header:
                    return
                handle = stack.enter_context(
                    _file(out / (name + ".csv")).open("x", encoding="utf-8", newline="")
                )
                w = csv.DictWriter(
                    handle, fieldnames=header or tuple(records[0]), lineterminator="\n"
                )
                w.writeheader()
                writers[name] = w
            writers[name].writerows(records)

        for t, x in stream:
            require(
                t == clock and t < stop and x.shape == (2 * DAY, len(names), 6),
                "missing or partial day",
            )
            if tail is not None:
                require(
                    np.array_equal(tail, x[:DAY], equal_nan=True),
                    "noncontiguous history",
                )
            tail = x[DAY:].copy()
            books = {
                k: rolling if k == "rolling" else Book(rules.name, k, names, t, t + DAY)
                for k in rules.policies
            }
            position = {
                k: tuple(len(getattr(b, a)) for a in LEDGER) for k, b in books.items()
            }
            rows = []
            cuts = []
            for j, (cut, requests) in enumerate(rules.scanner(t, x, strategy)):
                require(cut["tick"] == t + j == clock and j < DAY, "missing cut")
                wide += cut["wide"]
                alt += cut["liquid"]
                peak = max(peak, cut["liquid"])
                cuts.append(cut)
                rows.extend(requests)
                advance(clock, books, requests, idx, x[DAY + j], rules.kinds)
                clock += 1
            require(clock == t + DAY, "missing slices")
            dump("cuts", cuts, rules.cuts)
            dump("decisions", rows, rules.fields)
            for k, b in books.items():
                if k != "rolling":
                    b.summary()
                    written[k] += b.zeroed
                today = b.days[-1]
                when[k].append(today)
                curves[k].append(b.curve[-DAY - 1 :])
                dump("days", [{"policy": k, **today}])
                for name, offset in zip(LEDGER, position[k], strict=True):
                    dump(
                        name,
                        [
                            {
                                "policy": k,
                                "date": stamp(b.orders[r["order"]]["tick"])[:10],
                                **r,
                            }
                            for r in getattr(b, name)[offset:]
                        ],
                    )
            labels = outcomes(rows, t, x, idx, rules.horizon)
            dump("outcomes", labels, LABELS)
            for y in labels:
                k = y["kind"]
                count[k] += 1
                if y["change"] is not None:
                    seen[k] += 1
                    positive[k] += int(y["change"] > 0)
            if (clock - start) // DAY % 25 == 0 or clock == stop:
                print(stamp(clock), count, flush=True)
        require(clock == stop, "unfinished market")
        for table in LEDGER:
            if table not in writers:
                dump(table, [], ("policy", "date"))
    accounts = {
        k: rolling.summary() if k == "rolling" else independent(when[k], written[k])
        for k in rules.policies
    }
    for k, u in accounts.items():
        kind = k if k in rules.kinds else core
        require(count[kind] == u["orders"] + u["skipped"], "lost decisions")
    safe_npz(out / "equity.npz", **{k: np.asarray(path) for k, path in curves.items()})
    files = [n + ".csv" for n in TABLES] + ["equity.npz"]
    quality = {
        "series": series,
        "slices": stop - start,
        "decisions": count,
        "known": seen,
        "positive": positive,
        "wide": wide,
        "liquid": alt,
        "max_simultaneous": peak,
    }
    result = {
        "study": rules.name,
        "venue": "OKX spot",
        "primary": core,
        "start": FUNDS,
        "first_tick": start,
        "stop_tick": stop,
        "first": stamp(start),
        "stop": stamp(stop),
        "pairs": len(names),
        "previous_sha256": pins,
        "quality": quality,
        "accounts": accounts,
        "sha256": {f: file_hash(out / f) for f in files},
    }
    _save(out / "summary.json", result)
    return result


def run(series, sources, out):
    names, start, stop, stream = inputs(series, sources)
    return simulate(
        out, series, names, start, stop, stream, {s: a[1] for s, a in sources.items()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=DATES)
    parser.add_argument("output", type=Path)
    for k in SOURCES:
        parser.add_argument("--" + k, nargs=2, metavar=("FOLDER", "SHA256"))
    args = parser.parse_args()
    sources = {}
    for k in SOURCES:
        parts = getattr(args, k)
        if parts:
            sources[k] = (Path(parts[0]), parts[1])
    s = run(args.series, sources, args.output)
    print(file_hash(args.output / "summary.json"))
    for name, q in s["accounts"].items():
        print(name, q["bought"], q["won"], q["hit"], q["days"], q["net"], q["worst"])


if __name__ == "__main__":
    main()
