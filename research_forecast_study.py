"""Frozen offline multi-venue experiment. Generate and seal predictions before scoring."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from research_forecast_book import benchmark, portfolio, targets
from research_forecast_data import (
    COMMON,
    EXTRA,
    FIRST,
    HOUR,
    VENUES,
    WEEK,
    Panel,
    hashes,
    load,
    training_bounds,
)
from research_forecast_model import Model, fit
from research_forecast_parallel import concurrency, forecasts, select
from research_forecast_quality import evaluate, hac, naive, quality
from research_relay_study import digest, write

TZ = timezone(timedelta(hours=3))
PRED = "predictions.jsonl.gz"
LOCK = "frozen.json"
OUT = "outcomes.csv.gz"
CASES = ("base", "raw", "cost", "delay", "stress")
SOURCE = (
    "forecast_data",
    "forecast_model",
    "forecast_parallel",
    "forecast_book",
    "forecast_quality",
    "forecast_study",
    "joint_liquidity",
    "experts_book",
    "experts_data",
    "network_book",
    "breadth_cash",
    "relay_cash",
    "relay_study",
    "spot_portfolio",
    "network_data",
    "experts_votes",
    "barrier_data",
    "barrier_grid",
    "barrier_mix",
    "barrier_signals",
    "breadth_data",
    "breadth_features",
    "breadth_model",
    "breadth_search",
    "relay_data",
    "relay_features",
    "relay_grid",
    "relay_mix",
)


def read(f: Path) -> dict:
    return json.loads(f.read_bytes())


def date(stamp: int) -> str:
    return datetime.fromtimestamp(stamp, TZ).date().isoformat()


def protocol(folder: Path) -> dict:
    directory = Path(__file__).parent
    files = ["research_" + s + ".py" for s in SOURCE] + ["weekly_goal.py"]
    return {
        "version": 1,
        "first": FIRST,
        "n": COMMON,
        "single": EXTRA,
        "split": list(training_bounds(FIRST)),
        "input": hashes(folder),
        "code": {s: digest(directory / s) for s in files},
    }


def batches(panels: dict[str, Panel], model: Model, workers: int):
    for r, t in forecasts(panels, model, FIRST, COMMON, workers):
        yield r, t, True
    for r, t in forecasts(
        {"binance": panels["binance"]}, model, FIRST + COMMON * WEEK, 1, workers
    ):
        yield r, t, False


def stream(panels: dict[str, Panel], model: Model, workers: int, trace: list):
    for rows, t, primary in batches(panels, model, workers):
        chosen = select(rows, VENUES, 2) if primary else set()
        single = select(rows, ("binance",), 4)
        trace.extend(t)
        for r in rows:
            key = r["venue"], r["symbol"]
            r.update(
                selected=key in chosen, single_selected=key in single, primary=primary
            )
            yield (
                json.dumps(
                    r,
                    sort_keys=True,
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()


def frozen_model(p: Panel) -> Model:
    # Physically omit every price on or after FIRST before fitting.
    return fit(p.section(p.first, (FIRST - p.first) // WEEK), FIRST)


def publish_predictions(folder: Path, out: Path, workers: int):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("New, empty output folder required")
    spec = protocol(folder)
    panels = load(folder)
    model = frozen_model(panels["binance"])
    trace = []
    count = 0
    with (
        (out / PRED).open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=4
        ) as f,
    ):
        for line in stream(panels, model, workers, trace):
            f.write(line)
            count += 1
    perf = concurrency(trace)
    write(out / "timing.json", {"batches": trace})
    if protocol(folder) != spec:
        raise ValueError("Inputs changed during prediction")
    write(
        out / LOCK,
        {
            "spec": spec,
            "workers": workers,
            "baseline": naive(model),
            "support": list(model.support),
            "model": model.digest(),
            "counts": count,
            "parallel": perf,
            "timing": digest(out / "timing.json"),
            "predictions": digest(out / PRED),
        },
    )


def locked(folder: Path, out: Path) -> dict:
    record = read(out / LOCK)
    if (
        record["spec"] != protocol(folder)
        or record["predictions"] != digest(out / PRED)
        or record["timing"] != digest(out / "timing.json")
        or record["parallel"] != concurrency(read(out / "timing.json")["batches"])
    ):
        raise ValueError("Modified forecasts, timing, inputs or code")
    return record


def reproducibility(folder: Path, out: Path, workers: int = 1) -> dict:
    lock = locked(folder, out)
    tapes = load(folder)
    model = frozen_model(tapes["binance"])
    if lock["model"] != model.digest() or lock["baseline"] != naive(model):
        raise ValueError("Different model")
    checked = 0
    trace = []
    with gzip.open(out / PRED, "rb") as f:
        for line in stream(tapes, model, workers, trace):
            if f.readline() != line:
                raise ArithmeticError(f"Forecast mismatch at {checked}")
            checked += 1
        if f.read(1) or checked != lock["counts"]:
            raise ArithmeticError("Incomplete ledger")
    return {
        "matched": checked,
        "workers": workers,
        "timing": concurrency(trace),
        "frozen": digest(out / LOCK),
    }


def verified_rows(panels: dict[str, Panel], out: Path, record: dict):
    with gzip.open(out / PRED, "rb") as f:
        for w in range(EXTRA):
            primary = w < COMMON
            stamp = FIRST + w * WEEK
            block = []
            for v in sorted(VENUES if primary else ("binance",)):
                for name in panels[v].names:
                    row = json.loads(f.readline())
                    if (
                        (row["stamp"], row["venue"], row["symbol"]) != (stamp, v, name)
                        or row["asof"] != stamp - 1
                        or row["primary"] != primary
                    ):
                        raise ValueError("Invalid date, asset or venue")
                    block.append(row)
            multi = select(block, VENUES, 2) if primary else set()
            single = select(block, ("binance",), 4)
            for r in block:
                pair = (r["venue"], r["symbol"])
                if r["selected"] != (pair in multi) or r["single_selected"] != (
                    pair in single
                ):
                    raise ValueError("Mismatched predictions and orders")
            yield block, multi, single
        if f.read(1) or record["counts"] != sum(
            len(p.names) * COMMON for p in panels.values()
        ) + len(panels["binance"].names):
            raise ValueError("Unexpected prediction count")


def run_books(out: Path, panels: dict[str, Panel], multi: list, single: list) -> dict:
    books = {}
    for mode, horizon, allocation, slots in [
        ("primary", COMMON, multi, 2),
        ("single", EXTRA, single, 4),
    ]:
        market = {
            k: p.section(FIRST, horizon)
            for k, p in panels.items()
            if k == "binance" or mode == "primary"
        }
        weights = targets(market, allocation, slots)
        group = {}
        for case in CASES:
            group[case] = portfolio(market, weights, case)
        group["majors"] = portfolio(market, benchmark(market), "base")
        write(out / (mode + ".json"), group)
        books[mode] = group
    return books


def csv_file(path: Path, rows: list[dict]):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def ledger(out: Path, books: dict):
    rows = []
    for mode, group in books.items():
        for key, book in group.items():
            for w in book["weeks"]:
                rows.append(
                    dict(
                        portfolio=mode,
                        scenario=key,
                        week=date(w["start"]),
                        **{k: x for k, x in w.items() if k != "balances"},
                        **{v: w["balances"].get(v) for v in VENUES},
                    )
                )
    csv_file(out / "weekly.csv", rows)


def deals(book: dict) -> dict:
    result = {}
    for t in book["trades"]:
        key = (t["week"], t["venue"], t["symbol"])
        if key in result:
            raise ArithmeticError("Position entered twice")
        result[key] = t
    return result


def measured(panels: dict[str, Panel], out: Path, lock: dict, books: dict) -> dict:
    grouped = defaultdict(list)
    primary = deals(books["primary"]["base"])
    alone = deals(books["single"]["base"])
    compact = (
        "stamp",
        "outcome",
        "actual",
        "p_up",
        "p_net",
        "model_net",
        "correct",
        *[
            p + k
            for p in ("", "naive_")
            for k in (
                "brier",
                "brier_net",
                "log_loss",
                "absolute_error",
                "in_range",
                "interval_loss",
                "width",
            )
        ],
    )
    reasons = Counter()
    universe = defaultdict(set)
    with (
        (out / OUT).open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=4
        ) as f,
        io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as sink,
    ):
        output = None
        for w, (block, multi, single) in enumerate(verified_rows(panels, out, lock)):
            for row in block:
                v = row["venue"]
                s = row["symbol"]
                t = row["stamp"]
                p = panels[v]
                j = p.index(t)
                a = p.names.index(s)
                scores = evaluate(
                    row, float(p.x[j, a, 1]), float(p.x[j + 6, a, 0]), lock["baseline"]
                )
                short = {k: scores.get(k) for k in compact}
                if w < COMMON:
                    grouped["primary"].append(short)
                    grouped["venue_" + v].append(short)
                    grouped["status_" + row["status"]].append(short)
                    reasons[row["reason"]] += 1
                    if row["p_up"] is not None:
                        universe[v].add(s)
                    if row["eligible"]:
                        grouped["eligible"].append(short)
                    if row["selected"]:
                        grouped["selected"].append(short)
                if v == "binance":
                    grouped["single"].append(short)
                    if row["single_selected"]:
                        grouped["single_selected"].append(short)
                scores.update(
                    week=date(t), entry_time=t + 3 * HOUR, exit_time=t + 145 * HOUR
                )
                for prefix, lookup, orders in [
                    ("primary_", primary, multi),
                    ("single_", alone, single),
                ]:
                    position = lookup.pop((w, v, s), None)
                    if position and (v, s) not in orders:
                        raise ArithmeticError("Trade without a sealed forecast")
                    scores[prefix + "execution"] = (
                        "written_off"
                        if position and position["lost"]
                        else "filled"
                        if position
                        else "unfilled"
                        if (v, s) in orders
                        else "no_order"
                    )
                    for key in ("net", "debit", "credit", "units", "entry", "exit"):
                        scores[prefix + key] = position[key] if position else None
                if output is None:
                    columns = list(
                        dict.fromkeys(
                            [
                                "week",
                                "stamp",
                                "venue",
                                "symbol",
                                "status",
                                "reason",
                                "direction",
                                "p_up",
                                "p_down",
                                "p_net",
                                "low",
                                "median",
                                "high",
                                "actual",
                                "outcome",
                                "selected",
                                "primary_execution",
                                "primary_net",
                                *scores,
                                "actual_direction",
                                *compact,
                            ]
                        )
                    )
                    output = csv.DictWriter(sink, fieldnames=columns)
                    output.writeheader()
                output.writerow(scores)
    if primary or alone:
        raise ArithmeticError("Unmatched positions")
    for name in ["eligible", "selected", "single_selected"]:
        grouped.setdefault(name, [])
    return {
        "quality": {k: quality(q) for k, q in sorted(grouped.items())},
        "reasons": dict(reasons),
        "coverage": {k: len(v) for k, v in universe.items()},
    }


def score_run(folder: Path, out: Path):
    if (out / "result.json").exists():
        raise FileExistsError("Results already exist")
    lock = locked(folder, out)
    seal = digest(out / LOCK)
    panels = load(folder)
    multi = []
    single = []
    for w, (_, chosen, backup) in enumerate(verified_rows(panels, out, lock)):
        if w < COMMON:
            multi.append(chosen)
        single.append(backup)
    books = run_books(out, panels, multi, single)
    ledger(out, books)
    results = measured(panels, out, lock, books)
    for mode, group in books.items():
        results[mode] = {key: b["summary"] for key, b in group.items()}
        r = [z["ratio"] for z in group["base"]["weeks"]]
        results[mode + "_mean"] = hac(r)
    if seal != digest(out / LOCK) or lock != locked(folder, out):
        raise ValueError("Source changed while measuring")
    write(
        out / "result.json",
        dict(
            **results,
            lock=seal,
            files={
                s: digest(out / s)
                for s in ("primary.json", "single.json", "weekly.csv", OUT)
            },
        ),
    )


def verify(folder: Path, out: Path) -> dict:
    lock = locked(folder, out)
    report = read(out / "result.json")
    expected = {"primary.json", "single.json", "weekly.csv", OUT}
    if (
        digest(out / LOCK) != report["lock"]
        or set(report["files"]) != expected
        or any(digest(out / k) != report["files"][k] for k in expected)
    ):
        raise ValueError("Results have changed")
    for mode in ("primary", "single"):
        for key, book in read(out / (mode + ".json")).items():
            if book["summary"] != report[mode][key]:
                raise ValueError("Portfolio does not match report")
    with gzip.open(out / OUT, "rt", encoding="utf-8-sig", newline="") as f:
        n = sum(1 for _ in csv.reader(f)) - 1
    if n != lock["counts"]:
        raise ValueError("Incomplete outcome ledger")
    return {
        "predictions": n,
        "summary": digest(out / "result.json"),
        "hits": report["primary"]["base"]["hits"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("forecast", "score", "verify", "run", "serial")
    )
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    cfg = parser.parse_args()
    data = cfg.data
    out = cfg.output
    if cfg.step in ("forecast", "run"):
        publish_predictions(data, out, cfg.workers)
        print(json.dumps(read(out / LOCK)["parallel"]), flush=True)
    if cfg.step in ("score", "run"):
        score_run(data, out)
        print(json.dumps(read(out / "result.json")["primary"]["base"]), flush=True)
    if cfg.step in ("run", "verify", "score"):
        print(json.dumps(verify(data, out)), flush=True)
    if cfg.step == "serial":
        print(json.dumps(reproducibility(data, out, 1)), flush=True)


if __name__ == "__main__":
    main()
