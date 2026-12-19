"""Network demand, spot trend, a frozen rule, and independent repricing on a second venue."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from research_events_study import describe
from research_network_book import CASES, perfect, replay
from research_network_data import (
    DATA,
    Rule,
    Signals,
    Tape,
    features,
    grid,
    load,
    verify,
)
from research_relay_cash import quality, select
from research_relay_study import digest, sources, write
from weekly_goal import WEEKLY_CONTINUATION_PERCENT


def protocol(root: Path) -> dict:
    code = sources()
    for name in (
        "research_network_data",
        "research_network_book",
        "research_network_study",
        "research_breadth_cash",
        "research_events_study",
    ):
        code[name] = digest(Path(__file__).with_name(name + ".py"))
    return {
        "code": code,
        "calendar": {k: list(v) for k, v in DATA.items()},
        "data": verify(root, "development"),
        "rules": [asdict(r) for r in grid()],
        "goal": WEEKLY_CONTINUATION_PERCENT,
    }


def compare(p: Tape, signal: Signals, rule: Rule) -> dict:
    return {k: replay(p, rule, signal, "full", k) for k in ("base", "stress")}


def development(root: Path, run: Path):
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError("Use a new empty directory")
    record = protocol(root)
    write(run / "protocol.json", record)
    p = load(root, "development")
    signal = features(p, 4)
    rows = []
    for spec in record["rules"]:
        pair = compare(p, signal, Rule(**spec))
        decisions = [
            [(t["symbol"], t["entry"], t["exit"]) for t in pair[k]["trades"]] for k in ("base", "stress")
        ]
        code = hashlib.sha256(json.dumps(decisions, separators=(",", ":")).encode()).hexdigest()
        rows.append({"signal": code, "rule": spec, **{k: {"summary": pair[k]["summary"]} for k in pair}})
    ranked = sorted(range(len(rows)), key=lambda i: quality(rows[i]), reverse=True)
    unique = {}
    groups = {}
    for i in ranked:
        unique.setdefault(rows[i]["signal"], i)
        if all(
            not rows[i][k]["summary"]["lost"] and rows[i][k]["summary"]["active"] > 0
            for k in ("base", "stress")
        ):
            r = rows[i]["rule"]
            groups.setdefault((r["fast"], r["slow"], r["band"]), i)
    distinct = {}
    for i in groups.values():
        distinct.setdefault(rows[i]["signal"], i)
    pool = list(distinct.values())
    if not pool:
        raise ValueError("No candidates with capital remaining")
    eligible = [
        rows[i]
        for i in unique.values()
        if all(
            not rows[i][k]["summary"]["lost"] and rows[i][k]["summary"]["active"] > 0
            for k in ("base", "stress")
        )
    ]
    write(
        run / "train-results.json",
        {
            "configs": describe(rows),
            "unique": len(unique),
            "usable": describe(eligible),
            "pool": pool,
            "combinations": {},
            "rules": rows,
            "finalists": [rows[i]["rule"] for i in pool],
            "oracle": perfect(p),
        },
    )
    write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})


def locked(root: Path, run: Path) -> list[Rule]:
    f = run / "train-results.json"
    if json.loads((run / "protocol.json").read_bytes()) != protocol(root) or json.loads(
        (run / "short-list-lock.json").read_bytes()
    ) != {"digest": digest(f)}:
        raise ValueError("Protocol, inputs or shortlist changed")
    records = json.loads(f.read_bytes())
    finalists = [Rule(**spec) for spec in records["finalists"]]
    if not 1 <= len(finalists) <= 12 or len(set(finalists)) != len(finalists):
        raise ValueError("Invalid rule list")
    return finalists


def choice(root: Path, run: Path, pool: list[Rule], cases: list[dict]) -> dict:
    if len(cases) != len(pool):
        raise ValueError("Unfinished comparison")
    i = select("validation", cases)
    return {
        "index": i,
        "bundle": asdict(pool[i]),
        "rank": [list(quality(c)) for c in cases],
        "data": verify(root, "validation"),
        "protocol": digest(run / "protocol.json"),
        "validation": digest(run / "validation.json"),
        "training": digest(run / "train-results.json"),
    }


def validate(root: Path, run: Path):
    pool = locked(root, run)
    p = load(root, "validation")
    signal = features(p, 4)
    cases = [compare(p, signal, r) for r in pool]
    write(run / "validation.json", {"ledgers": cases, "oracle": perfect(p)})
    write(run / "choice.json", choice(root, run, pool, cases))


def frozen_choice(root: Path, run: Path) -> Rule:
    pool = locked(root, run)
    obj = json.loads((run / "choice.json").read_bytes())
    cases = json.loads((run / "validation.json").read_bytes())["ledgers"]
    if obj != choice(root, run, pool, cases):
        raise ValueError("Selected rule changed")
    return pool[obj["index"]]


def final_test(root: Path, run: Path):
    rule = frozen_choice(root, run)
    p = load(root, "test")
    copy = load(root, "replication")
    history = load(root, "earlier")
    base = features(p, 4)
    main = {k: replay(p, rule, base, "full", k) for k in CASES}
    secondary = {}
    early = {}
    for k in ("base", "stress"):
        tag = "" if k == "base" else "_stress"
        for mode in ("fee", "price", "passive", "stable"):
            secondary[mode + tag] = replay(p, rule, base, mode, k)
            if mode != "stable":
                early[mode + tag] = replay(history, rule, features(history, 4), mode, k)
        secondary["late" + tag] = replay(p, rule, features(p, 8), "full", k)
        secondary["replication" + tag] = replay(copy, rule, features(copy, 4), "full", k)
    write(
        run / "final.json",
        {
            "choice": digest(run / "choice.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
            "bundle": asdict(rule),
            "ledgers": main,
            "secondary": secondary,
            "earlier": early,
            "data": {k: verify(root, k) for k in ("test", "replication", "earlier")},
            "oracle": {"test": perfect(p), "replication": perfect(copy), "earlier": perfect(history)},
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
