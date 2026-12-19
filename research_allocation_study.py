"""Separate selection, validation and venue transfer of joint signals and partial spot exits."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from research_allocation_book import replay
from research_allocation_bound import ceiling
from research_allocation_bound import verify as check_upper
from research_allocation_data import (
    DATA,
    Features,
    Panel,
    Rule,
    decisions,
    features,
    grid,
    load,
    verify,
)
from research_events_study import describe
from research_relay_cash import Cases, quality, select
from research_relay_study import digest, sources, write
from weekly_goal import WEEKLY_CONTINUATION_PERCENT


def protocol(root: Path) -> dict:
    code = sources()
    for n in (
        "allocation_data",
        "allocation_book",
        "allocation_bound",
        "allocation_study",
        "network_data",
        "network_book",
        "events_study",
        "breadth_cash",
    ):
        name = "research_" + n
        code[name] = digest(Path(__file__).with_name(name + ".py"))
    return {
        "code": code,
        "calendar": {k: list(v) for k, v in DATA.items()},
        "data": verify(root, "development"),
        "rules": [asdict(x) for x in grid()],
        "goal": WEEKLY_CONTINUATION_PERCENT,
    }


def signature(pair: dict) -> str:
    # Two specs with identical trades count once even when nominal sell reasons differ.
    tx = [
        [
            (
                v["symbol"],
                v["entry"],
                [(f["time"], f["qty"], f["price"]) for f in v["fills"]],
            )
            for v in pair[k]["trades"]
        ]
        for k in ("base", "stress")
    ]
    return hashlib.sha256(json.dumps(tx, separators=(",", ":")).encode()).hexdigest()


def short_list(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Empty search")
    order = sorted(range(len(rows)), key=lambda i: quality(rows[i]), reverse=True)
    unique = {}
    distinct = {}
    groups = {}
    for i in order:
        key = rows[i]["path"]
        unique.setdefault(key, i)
        if any(
            rows[i][k]["summary"]["lost"] or not rows[i][k]["summary"]["active"]
            for k in ("base", "stress")
        ):
            continue
        distinct.setdefault(key, i)
        r = rows[i]["rule"]
        groups.setdefault((r["method"], r["policy"]), i)
    pool = list(dict.fromkeys(distinct[rows[i]["path"]] for i in groups.values()))
    if not pool:
        raise ValueError("No complete active portfolio")
    return {
        "configs": describe(rows),
        "unique": len(unique),
        "usable": describe([rows[i] for i in distinct.values()]),
        "pool": pool,
        "finalists": [rows[i]["rule"] for i in pool],
        "combinations": {},
        "rules": rows,
    }


def reference(p: Panel) -> dict:
    return {k: ceiling(p, k) for k in ("base", "stress")}


def compare(
    p: Panel,
    r: Rule,
    f: Features,
    limit: dict,
    *,
    weekly: bool = False,
    passive: bool = False,
) -> dict:
    orders = decisions(f, r)
    result = {}
    for k in ("base", "stress"):
        book = replay(p, r, f, k, orders, weekly, passive)
        check_upper(book, limit[k])
        result[k] = book
    return result


def development(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Expected empty folder")
    spec = protocol(root)
    write(out / "protocol.json", spec)
    p = load(root, "development")
    f = features(p, 2)
    limit = reference(p)
    rows = []
    for n, params in enumerate(spec["rules"], 1):
        pair = compare(p, Rule(**params), f, limit)
        rows.append(
            {
                "rule": params,
                "path": signature(pair),
                **{k: {"summary": v["summary"]} for k, v in pair.items()},
            }
        )
        if n % 64 == 0:
            print("evaluated", n, flush=True)
    file = out / "train-results.json"
    write(file, {"oracle": limit, **short_list(rows)})
    write(out / "short-list-lock.json", {"digest": digest(file)})


def read(root: Path, out: Path) -> list[Rule]:
    f = out / "train-results.json"
    if json.loads((out / "protocol.json").read_bytes()) != protocol(root) or json.loads(
        (out / "short-list-lock.json").read_bytes()
    ) != {"digest": digest(f)}:
        raise ValueError("Search or data changed")
    data = json.loads(f.read_bytes())
    selected = [Rule(**r) for r in data["finalists"]]
    if not 1 <= len(selected) <= 32 or len(set(selected)) != len(selected):
        raise ValueError("Wrong number of finalists")
    return selected


def choice(root: Path, out: Path, selected: list[Rule], cases: list[dict]) -> dict:
    if len(cases) != len(selected):
        raise ValueError("Missing validation data")
    i = select("validation", cases)
    return {
        "index": i,
        "bundle": asdict(selected[i]),
        "rank": [list(quality(c)) for c in cases],
        "data": verify(root, "validation"),
        "protocol": digest(out / "protocol.json"),
        "validation": digest(out / "validation.json"),
        "training": digest(out / "train-results.json"),
    }


def validate(root: Path, out: Path):
    selected = read(root, out)
    p = load(root, "validation")
    f = features(p, 2)
    upper = reference(p)
    cases = [compare(p, r, f, upper) for r in selected]
    write(out / "validation.json", {"ledgers": cases, "oracle": upper})
    write(out / "choice.json", choice(root, out, selected, cases))


def locked(root: Path, out: Path) -> Rule:
    selected = read(root, out)
    obj = json.loads((out / "choice.json").read_bytes())
    cases = json.loads((out / "validation.json").read_bytes())["ledgers"]
    if choice(root, out, selected, cases) != obj:
        raise ValueError("Rule or validation changed")
    return selected[obj["index"]]


def final_test(root: Path, out: Path):
    r = locked(root, out)
    panels = {k: load(root, k) for k in ("test", "replication", "earlier")}
    limits = {k: reference(q) for k, q in panels.items()}
    p = panels["test"]
    f = features(p, 2)
    main = compare(p, r, f, limits["test"])
    for k in Cases:
        if k not in main:
            main[k] = replay(p, r, f, k, decisions(f, r))
            check_upper(main[k], ceiling(p, k))
    secondary = {}
    early = {}
    for name, model in (
        ("replication", r),
        ("unfiltered", replace(r, regime="none")),
        ("hold", replace(r, policy="hold")),
        ("trend", replace(r, method="trend", regime="none", policy="hold")),
        ("weekly", r),
        ("passive", r),
        ("late", r),
    ):
        key = "replication" if name == "replication" else "test"
        q = panels[key]
        values = compare(
            q,
            model,
            features(q, 6 if name == "late" else 2),
            limits[key],
            weekly=name == "weekly",
            passive=name == "passive",
        )
        secondary[name] = values["base"]
        secondary[name + "_stress"] = values["stress"]
    old = panels["earlier"]
    for name, model in (("unfiltered", replace(r, regime="none")), ("passive", r)):
        values = compare(
            old, model, features(old, 2), limits["earlier"], passive=name == "passive"
        )
        early[name] = values["base"]
        early[name + "_stress"] = values["stress"]
    write(
        out / "final.json",
        {
            "choice": digest(out / "choice.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
            "bundle": asdict(r),
            "ledgers": main,
            "secondary": secondary,
            "earlier": early,
            "data": {k: verify(root, k) for k in panels},
            "oracle": limits,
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
