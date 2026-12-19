"""Choose on Binance development data; measure the fixed rule on a separate Bybit event sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from itertools import product
from pathlib import Path

from research_events_cash import CASES, replay
from research_events_data import (
    FAMILIES,
    GRACE,
    HOLDS,
    HOUR,
    LAG,
    M0,
    MINIMUMS,
    OBSERVATIONS,
    STAGES,
    TURN,
    WEEK,
    Launch,
    O,
    Rule,
    checked,
    decode,
    eligible,
    encode,
    grid,
    read,
)
from research_relay_cash import quality, select
from research_relay_study import digest, sources, write
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

EXCLUDED = frozenset(
    [
        "AAPLX",
        "AMZNX",
        "COINX",
        "CRCLX",
        "GOOGLX",
        "HOODX",
        "MCDX",
        "METAX",
        "NVDAX",
        "SPCXX",
        "TSLAX",
        "LBTC",
        "USAT",
        "AEDZ",
    ]
)


def perfect(group: list[tuple[int, int, float, str]]) -> float:
    """One continuous cash allocation. Forget a used name after its final decision hour."""
    opportunities: list[list[tuple[int, float, int]]] = [[] for _ in range(168)]
    identifiers = {s: 1 << i for i, s in enumerate(sorted({x[3] for x in group}))}
    possible = [0] * 169
    for start, end, ratio, symbol in group:
        if ratio <= 1:
            continue
        bit = identifiers[symbol]
        opportunities[start].append((end + 1, ratio, bit))
        possible[start] |= bit
    for i in reversed(range(168)):
        possible[i] |= possible[i + 1]
    cash: list[dict[int, float]] = [{} for _ in range(169)]
    cash[0][0] = 1.0
    for i, trades in enumerate(opportunities):
        for used, balance in cash[i].items():
            mask = used & possible[i + 1]
            cash[i + 1][mask] = max(cash[i + 1].get(mask, 0.0), balance)
            for free, k, bit in trades:
                if used & bit:
                    continue
                mask = (used | bit) & possible[free]
                cash[free][mask] = max(cash[free].get(mask, 0.0), balance * k)
    return cash[-1][0]


def diagnostic(items: list[Launch], first: int, weeks: int) -> dict:
    """Hindsight only. One unit of capital, free choice of non-overlapping trades, no lot or size caps."""
    checked(items, first, weeks)
    events = [0] * weeks
    opportunities = [0] * weeks
    entries = [0] * weeks
    edges: list[list[tuple[int, int, float, str]]] = [[] for _ in range(weeks)]
    c = CASES["base"]
    friction = float((1 - c.fee) * (1 - c.impact) / ((1 + c.fee) * (1 + c.impact)))
    for e in items:
        w = (e.first - first) // WEEK
        events[w] += 1
        offset = (e.first - first - w * WEEK) // HOUR
        for observe, hold in product(OBSERVATIONS, HOLDS):
            if offset + observe + LAG + hold + GRACE >= 168:
                continue
            if not eligible(e, Rule(observe, hold, 1, "all", 0, MINIMUMS[0])):
                continue
            entry = observe + c.delay
            price = float(e.x[entry, O])
            if not math.isfinite(price):
                continue
            entries[w] += 1
            due = entry + hold
            t = due
            while t < due + GRACE and not math.isfinite(e.x[t, O]):
                t += 1
            px = float(e.x[t, O])
            if math.isfinite(px):
                opportunities[w] += 1
                edges[w].append((offset + observe, offset + t, px / price * friction, e.symbol))
    factors = [perfect(group) for group in edges]
    return {
        "weeks": weeks,
        "symbols": len(items),
        "events": events,
        "opportunities": opportunities,
        "empty": events.count(0),
        "no_window": opportunities.count(0),
        "no_entry": entries.count(0),
        "factors": factors,
        "hits": sum(x >= 1 + WEEKLY_CONTINUATION_PERCENT / 100 for x in factors),
    }


def protocol(root: Path) -> dict:
    code = sources()
    for module in (
        "research_breadth_cash",
        "research_events_data",
        "research_events_cash",
        "research_events_study",
    ):
        code[module] = digest(Path(__file__).with_name(module + ".py"))
    return {
        "code": code,
        "goal": WEEKLY_CONTINUATION_PERCENT,
        "file": digest(root / "binance-development.json"),
        "stages": {k: list(v) for k, v in STAGES.items()},
        "exclusions": sorted(EXCLUDED),
        "grid": [encode(x) for x in grid()],
    }


def evaluate(items: list[Launch], r: Rule, stage: str):
    a, b = STAGES[stage]
    return {k: replay(items, r, k, a, (b - a) // WEEK) for k in ("base", "stress")}


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0}
    base = [t["base"]["summary"] for t in rows]
    return {
        "count": len(rows),
        "positive": sum(x["total"] > 0 for x in base),
        "both_positive": sum(min(t[k]["summary"]["total"] for k in ("base", "stress")) > 0 for t in rows),
        "both_adjusted": sum(min(t[k]["summary"]["adjusted"] for k in ("base", "stress")) > 0 for t in rows),
        "every": sum(s["hits"] == s["n"] for s in base),
        "maximum": max(s["hits"] for s in base),
    }


def short_list(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No rules to evaluate")
    ranking = sorted(range(len(rows)), key=lambda i: quality(rows[i]), reverse=True)
    unique = {}
    for i in ranking:
        unique.setdefault(rows[i]["signature"], i)
    viable = [
        i
        for i in unique.values()
        if all(
            not rows[i][k]["summary"]["lost"] and rows[i][k]["summary"]["active"] > 0
            for k in ("base", "stress")
        )
    ]
    pool = []
    for family in FAMILIES:
        pool.extend([i for i in viable if rows[i]["rule"]["family"] == family][:2])
    pool.extend(i for i in viable if i not in pool and len(pool) < 24)
    if not pool:
        raise ValueError("No active rules without write-offs")
    return {
        "configs": describe(rows),
        "unique": len(unique),
        "usable": describe([rows[i] for i in viable]),
        "pool": pool,
        "finalists": [rows[i]["rule"] for i in pool],
        "combinations": {},
        "rules": [
            {
                "spec": r["rule"],
                "signature": r["signature"],
                "rank": list(quality(r)),
                "cases": {key: r[key]["summary"] for key in ("base", "stress")},
            }
            for r in rows
        ],
    }


def selection(stage: str, items: list[dict]) -> int:
    return select(stage, items)


def development(root: Path, run: Path):
    run.mkdir(exist_ok=True, parents=True)
    if any(run.iterdir()):
        raise FileExistsError("Use a new empty directory")
    record = protocol(root)
    write(run / "protocol.json", record)
    events = read(root / "binance-development.json", "development", "binance")
    rows = []
    for i, spec in enumerate(record["grid"], 1):
        pair = evaluate(events, decode(spec), "development")
        path = [
            [(t["symbol"], t["entry"], t["exit"], t["units"]) for t in pair[k]["trades"]]
            for k in ("base", "stress")
        ]
        signature = hashlib.sha256(json.dumps(path, separators=(",", ":")).encode()).hexdigest()
        rows.append(
            {
                "signature": signature,
                "rule": spec,
                **{k: {"summary": pair[k]["summary"]} for k in ("base", "stress")},
            }
        )
        if i % 240 == 0:
            print("Checked", i, "of", len(record["grid"]), flush=True)
    start, end = STAGES["development"]
    report = short_list(rows)
    report["diagnostic"] = diagnostic(events, start, (end - start) // WEEK)
    write(run / "train-results.json", report)
    write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})


def locked(root: Path, run: Path) -> list[Rule]:
    file = run / "train-results.json"
    if json.loads((run / "protocol.json").read_bytes()) != protocol(root) or json.loads(
        (run / "short-list-lock.json").read_bytes()
    ) != {"digest": digest(file)}:
        raise ValueError("Changed development sample, code or shortlist")
    pool = [decode(r) for r in json.loads(file.read_bytes())["finalists"]]
    if not 1 <= len(pool) <= 24 or len(set(pool)) != len(pool):
        raise ValueError("Bad event rule selection")
    return pool


def choice(root: Path, run: Path, pool: list[Rule], cases: list[dict]) -> dict:
    if len(cases) != len(pool):
        raise ValueError("Incomplete comparison")
    i = selection("validation", cases)
    return {
        "index": i,
        "bundle": encode(pool[i]),
        "rank": [list(quality(c)) for c in cases],
        "file": digest(root / "binance-validation.json"),
        "protocol": digest(run / "protocol.json"),
        "validation": digest(run / "validation.json"),
        "training": digest(run / "train-results.json"),
    }


def validate(root: Path, run: Path):
    pool = locked(root, run)
    events = read(root / "binance-validation.json", "validation", "binance")
    dev = read(root / "binance-development.json", "development", "binance")
    if {a.symbol for a in dev}.intersection(a.symbol for a in events):
        raise ValueError("An existing name is not a new listing")
    cases = [evaluate(events, r, "validation") for r in pool]
    write(run / "validation.json", {"ledgers": cases})
    write(run / "choice.json", choice(root, run, pool, cases))


def frozen_choice(root: Path, run: Path) -> Rule:
    pool = locked(root, run)
    picked = json.loads((run / "choice.json").read_bytes())
    cases = json.loads((run / "validation.json").read_bytes())["ledgers"]
    if picked != choice(root, run, pool, cases):
        raise ValueError("Selection changed")
    return pool[picked["index"]]


def observed(items: list[Launch], trades: list[dict]) -> dict:
    names = {e.symbol: e for e in items}
    seen = large = different = 0
    for t in trades:
        e = names[t["symbol"]]
        for clock, price, amount in (("entry", "open", "debit"), ("exit", "close", "credit")):
            j = (t[clock] - e.first) // HOUR
            px = e.x[j, M0]
            if math.isfinite(px):
                seen += 1
                different += int(px != t[price])
                large += int(t[amount] > 0.05 * e.x[j, TURN])
    return {"trades": len(trades), "observed": seen, "different": different, "large": large}


def final_test(root: Path, run: Path):
    rule = frozen_choice(root, run)
    events = read(root / "bybit-test.json", "test", "bybit")
    linked = read(root / "binance-test.json", "test", "binance")
    previous = json.loads((root / "prior.json").read_bytes())
    if not isinstance(previous, list) or any(not isinstance(s, str) or not s.isalnum() for s in previous):
        raise ValueError("Invalid training instrument names")
    prior = set(previous)
    training = {
        e.symbol
        for period in ("development", "validation")
        for e in read(root / f"binance-{period}.json", period, "binance")
    }
    if (
        len(previous) != len(prior)
        or not training.issubset(prior)
        or prior.intersection(e.symbol for e in linked)
    ):
        raise ValueError("Earlier symbols do not match Binance history")
    start, stop = STAGES["test"]
    n = (stop - start) // WEEK
    ledgers = {k: replay(events, rule, k, start, n) for k in CASES}
    secondary = {f"m{m * 60}": replay(events, rule, "base", start, n, minute=m) for m in (0, 1, 5)}
    for case in ("base", "stress"):
        for key, items, r in (
            ("binance", linked, rule),
            ("fresh", [e for e in events if e.symbol not in prior], rule),
            ("crypto", [e for e in events if e.symbol not in EXCLUDED], rule),
            ("control", events, replace(rule, family="all", strict=0)),
        ):
            secondary[key + ("_stress" if case == "stress" else "")] = replay(items, r, case, start, n)
    write(
        run / "final.json",
        {
            "choice": digest(run / "choice.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
            "data": {
                name: digest(root / name) for name in ("binance-test.json", "bybit-test.json", "prior.json")
            },
            "bundle": encode(rule),
            "ledgers": ledgers,
            "secondary": secondary,
            "coverage": observed(events, ledgers["base"]["trades"]),
            "diagnostic": diagnostic(events, start, n),
            "reference": diagnostic(linked, start, n),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"development": development, "validation": validate, "test": final_test}
    parser.add_argument("period", choices=steps)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    steps[args.period](args.data, args.run)


if __name__ == "__main__":
    main()
