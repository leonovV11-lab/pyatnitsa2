"""Frozen market votes, disjoint ranking and verification, followed by one sealed extra week."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_experts_data import DAY, WARM, Market, load
from research_joint_data import END, TEST
from research_options_data import verified
from research_pairwise_book import CASES, Week, inputs, replay
from research_pairwise_data import START, WEEK, calendar, sample
from research_pairwise_study import protocol as paired
from research_relay_study import digest, write
from research_spot_portfolio import midnight
from research_vote_grid import (
    BUCKETS,
    DAYS,
    FACTORS,
    SEED,
    N,
    ballots,
    choose_path,
    describe,
    permits,
    reorder,
    scan,
    utility,
)
from research_vote_signals import extend, panel, route, unit_results

FIRST = midnight("2019-01-07")
TAGS = ("wide", "mirror", "kucoin", "bybit", "extra")
CODE = ("research_vote_grid", "research_vote_signals", "research_vote_study")


def protocol(root: Path) -> dict:
    base = paired(root.resolve().parent.parent / "pairwise" / "data")
    source = base["source"].copy()
    for module in CODE:
        source[module] = digest(Path(__file__).with_name(module + ".py"))
    return {
        "code": source,
        "assets": base["data"],
        "notes": digest(root.parent / "plan.md"),
        "calendar": [FIRST, START, TEST, END, END + WEEK],
        "seed": SEED,
        "days": list(DAYS),
        "factors": list(FACTORS),
        "primary": TAGS[0],
        "goal_pct": base["goal_pct"],
        "panels": list(TAGS),
        "baskets": list(BUCKETS),
    }


def combine(a: Market, b: Market) -> Market:
    if (
        a.venue != b.venue
        or a.names != b.names
        or a.first + a.days * DAY != b.first
        or not np.array_equal(a.x[-WARM:], b.x[:WARM], equal_nan=True)
    ):
        raise ValueError("Incompatible historical calendars")
    return type(a)(a.venue, a.first, a.names, np.concatenate((a.x, b.x[WARM:])))


def history(root: Path, selection: bool) -> Market:
    loc = root.resolve().parent.parent / "experts" / "data"
    a = load(loc, "earlier")
    if not selection:
        return calendar(a, FIRST, START)
    return calendar(combine(a, load(loc, "wide")), START, TEST)


def read_extra(root: Path, p: Market) -> Market:
    f = root / "extra.npz"
    verified(f)
    with np.load(f, allow_pickle=False) as t:
        if (
            set(t.files) != {"first", "names", "x"}
            or t["first"].shape
            or t["first"].dtype.kind != "i"
            or t["names"].dtype.kind != "U"
            or int(t["first"]) != END - WEEK
        ):
            raise ValueError("Unexpected additional data")
        return extend(p, tuple(t["names"].tolist()), int(t["first"]), t["x"])


def winner(pool: list[dict]) -> dict:
    if len(pool) != 10:
        raise ValueError("Incomplete final ranking")
    ranking = []
    for pair in pool:
        a = [pair[k]["summary"] for k in CASES]
        ok = all(
            d["active"] >= 26
            and d["adjusted"] > 0
            and d["draw"] < 0.4
            and not d["lost"]
            for d in a
        )
        ranking.append(
            [
                int(ok),
                min(d["hits"] for d in a),
                min(d["adjusted"] for d in a),
                -max(d["draw"] for d in a),
            ]
        )
    return {
        "index": max(range(len(pool)), key=ranking.__getitem__),
        "passed": sum(int(x[0]) for x in ranking),
        "rank": ranking,
    }


def search(p: Market) -> dict:
    if p.first != FIRST or p.days != 7 * N:
        raise ValueError("Wrong number of development weeks")
    ready, bits, target = panel(p)
    data = inputs(p)
    raw, hit = unit_results(p, data, target)
    pay = utility(raw, hit)
    order = reorder()
    grid = ballots()
    results = scan(bits, ready, pay, order, grid)
    selected = grid[results["index"][0]]
    rank = sorted(range(3), key=lambda j: -results["score"][0][j])
    paths = choose_path(permits(bits, ready, selected), rank)
    return {
        "results": results,
        "rules": selected.tolist(),
        "priority": rank,
        "criteria": [describe(g) for g in selected],
        "ready": ready.tolist(),
        "bits": bits.astype(int).tolist(),
        "pay": pay.tolist(),
        "ratios": raw.tolist(),
        "hits": hit.tolist(),
        "orders": order.tolist(),
        "compounded": portfolios(p, data, target, paths),
    }


def decisions(
    p: Market, g: np.ndarray, priority: list[int]
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    ready, bits, targets = panel(p)
    active = permits(bits, ready, g)
    if active.shape != (3, p.days // 7):
        raise ValueError("Three chosen ballots required")
    paths = choose_path(active, priority)
    rows = []
    for w in range(p.days // 7):
        rows.append(
            {
                "start": p.first + w * WEEK,
                "ready": bool(ready[w]),
                "ids": [[p.names[i] for i in np.flatnonzero(z[w])] for z in targets],
                "votes": bits[w, g].astype(int).tolist(),
                "active": active[:, w].tolist(),
                "decisions": paths[:, w].tolist(),
            }
        )
    return targets, paths, rows


def controls(p: Market, data: list[Week], targets: np.ndarray) -> dict:
    alternatives = {}
    majors = np.zeros_like(targets[0])
    majors[:, [p.names.index("BTC"), p.names.index("ETH")]] = 0.5
    majors[targets[0].sum(1) == 0] = 0
    for name, target in zip((*BUCKETS, "majors"), (*targets, majors), strict=True):
        for key in CASES:
            alternatives[name + ("_stress" if key == "stress" else "")] = replay(
                p, data, target, key
            )
    return alternatives


def portfolios(
    p: Market, data: list[Week], targets: np.ndarray, paths: np.ndarray
) -> dict:
    return {
        "books": [
            {k: replay(p, data, route(targets, a), k) for k in CASES} for a in paths
        ],
        "secondary": controls(p, data, targets),
    }


def evaluate(p: Market, g: np.ndarray, priority: list[int], index: int) -> dict:
    if not 0 <= index < 10:
        raise ValueError("Unknown combination")
    targets, paths, rows = decisions(p, g, priority)
    data = inputs(p)
    selected = route(targets, paths[index])
    primary = {key: replay(p, data, selected, key) for key in CASES}
    alternatives = controls(p, data, targets)
    raw, hits = unit_results(p, data, targets)
    return {
        "ledgers": primary,
        "secondary": alternatives,
        "index": index,
        "rows": rows,
        "proxy": {
            "ratios": raw.tolist(),
            "hit": hits.tolist(),
            "any_hits": hits.any(1).sum(1).tolist(),
            "common_hits": int(hits.all(0).any(0).sum()),
        },
    }


def same_prefix(old: dict, new: dict) -> None:
    if (
        len(new["rows"]) != len(old["rows"]) + 1
        or old["rows"] != new["rows"][:-1]
        or old["index"] != new["index"]
    ):
        raise ValueError("Historical decisions changed")
    for field in ("ledgers", "secondary"):
        for key, book in old[field].items():
            b = new[field][key]
            if (
                book["weeks"] != b["weeks"][:-1]
                or book["daily"] != b["daily"][:-7]
                or book["trades"]
                != [t for t in b["trades"] if t["week"] < len(old["rows"])]
            ):
                raise ValueError("Historical replay changed")
    for name in ("ratios", "hit"):
        if not np.array_equal(
            old["proxy"][name], np.array(new["proxy"][name])[:, :, :-1]
        ):
            raise ValueError("Proxy has changed")


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def develop(root: Path, out: Path):
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Use empty output folder")
    ref = out / "protocol.json"
    write(ref, protocol(root))
    result = out / "train-results.json"
    write(result, search(history(root, False)))
    write(
        out / "short-list-lock.json",
        {"protocol": digest(ref), "training": digest(result)},
    )


def frozen(root: Path, out: Path) -> tuple[np.ndarray, list[int]]:
    ref = out / "protocol.json"
    result = out / "train-results.json"
    if protocol(root) != read(ref) or read(out / "short-list-lock.json") != {
        "protocol": digest(ref),
        "training": digest(result),
    }:
        raise ValueError("Changed study or training results")
    row = read(result)
    return np.array(row["rules"], dtype=np.int16), row["priority"]


def choice(out: Path, books: list[dict]) -> dict:
    return dict(
        **winner(books),
        training=digest(out / "short-list-lock.json"),
        validation=digest(out / "validation.json"),
    )


def validate(root: Path, out: Path):
    g, priority = frozen(root, out)
    p = history(root, True)
    targets, paths, rows = decisions(p, g, priority)
    data = inputs(p)
    all_books = portfolios(p, data, targets, paths)
    write(out / "validation.json", {**all_books, "rows": rows})
    write(out / "choice.json", choice(out, all_books["books"]))


def run(root: Path, out: Path, tag: str):
    if tag not in TAGS:
        raise ValueError("Unknown calendar")
    g, priority = frozen(root, out)
    lock = out / "choice.json"
    selected = read(lock)
    if selected != choice(out, read(out / "validation.json")["books"]):
        raise ValueError("Changed ranking")
    file = out / (tag + ".json")
    if file.exists():
        raise FileExistsError("Existing test")
    if tag != "wide" and not (out / "wide.json").exists():
        raise ValueError("Primary run required")
    p = sample(
        root.resolve().parent.parent / "pairwise" / "data",
        "wide" if tag == "extra" else tag,
    )
    if p.first != TEST or p.days != 7 * 102:
        raise ValueError("Unregistered sample")
    if tag == "extra":
        p = read_extra(root, p)
    doc = evaluate(p, g, priority, selected["index"])
    if tag == "extra":
        old = out / "wide.json"
        same_prefix(read(old), doc)
        doc.update(original=digest(old), extra=verified(root / "extra.npz"))
    write(file, dict(choice=digest(lock), market=p.venue, **doc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("development", "validation", *TAGS))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.step == "development":
        develop(args.data, args.out)
    elif args.step == "validation":
        validate(args.data, args.out)
    else:
        run(args.data, args.out, args.step)
