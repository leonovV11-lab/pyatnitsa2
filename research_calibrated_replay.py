"""Execute sealed decisions in the original historical ledger. No exchange services."""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from research_calibrated_data import MarketSet
from research_calibrated_forecast import EARLY, POLICIES, STUDIES, Study, choices
from research_calibrated_metrics import Observation, Quality, compare_trades, observe
from research_forecast_book import portfolio
from research_forecast_data import EXTRA, FIRST, WEEK, Panel
from research_forecast_model import finite
from research_forecast_study import date
from research_relay_study import write

PRED = "predictions.jsonl.gz"
OUT = "outcomes.csv.gz"
CASES = ("base", "raw", "stress", "cost", "delay")


def valid_block(block: dict, t: int, panels: dict[str, Panel]):
    venues = sorted(panels) if t >= FIRST else ["binance"]
    keys = [(v, s) for v in venues for s in panels[v].names]
    rows = block["rows"]
    if t != block["stamp"] or [(r["venue"], r["symbol"]) for r in rows] != keys:
        raise ValueError("Missing or reordered prediction")
    if any(
        r["stamp"] != t
        or r["asof"] != t - 1
        or r["v2"]["last_label"] != t - 2 * WEEK
        or r["v2"]["first_label"] > r["v2"]["last_label"]
        for r in rows
    ):
        raise ValueError("Prediction dates do not match")
    if choices(rows, t) != block["orders"]:
        raise ValueError("Decision mismatch")


def blocks(out: Path, market: MarketSet) -> Iterator[dict]:
    with gzip.open(out / PRED, "rb") as f:
        for t in range(EARLY, FIRST + EXTRA * WEEK, WEEK):
            block = json.loads(f.readline())
            valid_block(block, t, market.panels)
            if any(
                r["group"] != market.group(r["venue"], r["symbol"])
                for r in block["rows"]
            ):
                raise ValueError("Inconsistent market membership")
            yield block
        if f.read(1):
            raise ValueError("Unregistered horizon")


def allocate(
    panels: dict[str, Panel], orders: list, slots: int
) -> dict[str, np.ndarray]:
    """Every portfolio has its own single initial deposit, divided across venues."""
    n = len(orders)
    if (
        slots not in (2, 4)
        or not panels
        or not n
        or any(p.days != n * 7 for p in panels.values())
    ):
        raise ValueError("Invalid allocation window")
    z = {v: np.zeros((n, len(p.names))) for v, p in panels.items()}
    for i, pairs in enumerate(orders):
        if len(pairs) > 8 or len({s for v, s in pairs}) != len(pairs):
            raise ValueError("Duplicate asset or global capacity breached")
        for v, s in pairs:
            if v not in z:
                raise ValueError("Unfunded venue")
            z[v][i, panels[v].names.index(s)] = 1 / slots
    if any(np.any(w.sum(1) > 1.0) for w in z.values()):
        raise ValueError("Venue capacity breached")
    return z


def run(panels: dict[str, Panel], scope: Study, orders: list, case: str) -> dict:
    tapes = {v: panels[v].section(scope.start, scope.weeks) for v in scope.venues}
    return portfolio(tapes, allocate(tapes, orders, scope.slots), case)


def books(out: Path, market: MarketSet) -> tuple[dict, dict]:
    orders = defaultdict(list)
    for b in blocks(out, market):
        for name, order in b["orders"].items():
            for rule in POLICIES:
                orders[name, rule].append(order[rule])
    fills = {}
    summaries = {}
    weekly = []
    for name, scope in STUDIES.items():
        strategies = {}
        for rule in POLICIES:
            cases = (
                CASES
                if rule == "v2"
                else ("base", "raw")
                if rule == "v1"
                else ("base",)
            )
            for case in cases:
                book = run(market.panels, scope, orders[name, rule], case)
                strategies[f"{rule}_{case}"] = book
                for w in book["weeks"]:
                    weekly.append(
                        dict(
                            study=name,
                            rule=rule,
                            case=case,
                            week=date(w["start"]),
                            **{k: v for k, v in w.items() if k != "balances"},
                            balances=json.dumps(w["balances"], sort_keys=True),
                        )
                    )
                if case == "base":
                    for trade in book["trades"]:
                        index = (
                            name,
                            rule,
                            trade["signal"],
                            trade["venue"],
                            trade["symbol"],
                        )
                        if index in fills:
                            raise ValueError("Repeated instrument")
                        fills[index] = trade
        write(out / (name + ".json"), strategies)
        summaries[name] = {
            "books": {k: s["summary"] for k, s in strategies.items()},
            "weekly_return_difference": compare_trades(
                strategies["v2_base"], strategies["v1_base"]
            ),
            "vs_ungated": compare_trades(
                strategies["v2_base"], strategies["ungated_base"]
            ),
        }
    table(out / "weekly.csv", weekly)
    return summaries, fills


def table(path: Path, rows: list[dict]):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def csv_tape(path: Path):
    with (
        path.open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=4
        ) as z,
        io.TextIOWrapper(z, encoding="utf-8-sig", newline="") as f,
    ):
        yield f


def flatten(r: dict, label: dict, active: dict) -> dict:
    return dict(
        week=date(r["stamp"]),
        **{k: v for k, v in r.items() if k != "v2"},
        **{"v2_" + k: v for k, v in r["v2"].items()},
        **label,
        entry_time=r["stamp"] + 3 * 3600,
        exit_time=r["stamp"] + 145 * 3600,
        **{k + "_orders": "|".join(active[k]) for k in POLICIES},
    )


def score(out: Path, market: MarketSet) -> dict:
    summary, fills = books(out, market)
    quality = defaultdict(Quality)
    trades = defaultdict(Observation)
    by_week = defaultdict(list)
    by_venue = defaultdict(Quality)
    counts = defaultdict(set)
    trade_rows = []
    writer = None
    indexes = {
        v: {s: i for i, s in enumerate(p.names)} for v, p in market.panels.items()
    }
    with csv_tape(out / OUT) as f:
        for b in blocks(out, market):
            t = b["stamp"]
            start = {v: p.index(t) for v, p in market.panels.items() if t >= p.first}
            picks = defaultdict(list)
            for name, basket in b["orders"].items():
                by_week[name].append(t)
                for rule, ids in basket.items():
                    for v, s in ids:
                        picks[v, s].append((name, rule))
            for r in b["rows"]:
                v, s = r["venue"], r["symbol"]
                p = market.panels[v]
                a, j = start[v], indexes[v][s]
                label = observe(r, finite(p.x[a, j, 1]), finite(p.x[a + 6, j, 0]))
                active = {k: [] for k in POLICIES}
                for name in b["orders"]:
                    if STUDIES[name].accepts(r):
                        quality[name].add(r, label)
                        if r["p_net"] is not None:
                            counts[name].add((v, s))
                        if name in {"all", "fresh"}:
                            by_venue[name, v].add(r, label)
                for name, rule in picks.get((v, s), ()):
                    deal = fills.pop((name, rule, t, v, s), None)
                    active[rule].append(name)
                    trades[name, rule].add(r, deal)
                    trade_rows.append(
                        dict(
                            study=name,
                            rule=rule,
                            week=date(t),
                            venue=v,
                            symbol=s,
                            v1_p=r["p_net"],
                            v2_p=r["v2"]["p_net"],
                            raw=label["actual"],
                            unit_net=label["unit_net"],
                            filled=deal is not None,
                            **{
                                k: deal[k] if deal else None
                                for k in (
                                    "signal",
                                    "entry",
                                    "exit",
                                    "buy",
                                    "sell",
                                    "units",
                                    "debit",
                                    "credit",
                                    "gross",
                                    "cost",
                                    "net",
                                    "lost",
                                )
                            },
                        )
                    )
                line = flatten(r, label, active)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(line))
                    writer.writeheader()
                writer.writerow(line)
    if fills:
        raise ValueError("Unmatched ledger")
    if trade_rows:
        table(out / "orders.csv", trade_rows)
    else:
        with (out / "orders.csv").open("x", encoding="utf-8") as empty:
            empty.write("study,rule,week,venue,symbol\n")
    for name, scope in STUDIES.items():
        stamps = by_week[name]
        if len(stamps) != scope.weeks:
            raise ValueError("Wrong calendar length")
        obs = {rule: trades[name, rule].finish(stamps) for rule in POLICIES}
        for rule, d in obs.items():
            base = summary[name]["books"][rule + "_base"]
            if (d["trades"], d["wins"]) != (base["trades"], base["wins"]):
                raise ValueError("Ledger mismatch")
        summary[name].update(
            quality=quality[name].finish(stamps),
            trades=obs,
            first=date(stamps[0]),
            last=date(stamps[-1]),
            instruments=len(counts[name]),
            symbols=len({s for v, s in counts[name]}),
            by_venue={
                v: q.finish(stamps) for (n, v), q in by_venue.items() if n == name
            },
        )
    return summary
