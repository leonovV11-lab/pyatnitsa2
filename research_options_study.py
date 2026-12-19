"""Evaluate the frozen option-conditioned allocation and its controls on one spot account."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_experts_book import replay
from research_experts_data import Market, previous
from research_funding_study import paired
from research_options_data import (
    EARLY,
    END,
    NAMES,
    SAMPLES,
    START,
    Surface,
    benchmark,
    load_index,
    sample,
    verified,
)
from research_options_policy import (
    BASKETS,
    MEMORY,
    MODES,
    WEEK,
    Record,
    baskets,
    choose,
    context,
    labels,
)
from research_relay_study import digest, sources, write
from weekly_goal import WEEKLY_CONTINUATION_PERCENT, WEEKLY_PROFIT_TARGET

Pair = tuple[Record, Record]


def records(
    p: Market, v: Surface, w: int, outcome: tuple[np.ndarray, np.ndarray]
) -> Pair:
    t = p.first + w * WEEK
    return (
        Record(t, context(p, v, w, 0), *outcome),
        Record(t, context(p, v, w, 24), *outcome),
    )


def seed(root: Path, v: Surface) -> list[Pair]:
    result = []
    for year in (1, 2):
        p = benchmark(root, year)
        for w in range(p.days // 7):
            result.append(records(p, v, w, labels(p, w, baskets(p, w))))
    if (
        len(result) != MEMORY
        or result[0][0].stamp != EARLY
        or result[-1][0].stamp + WEEK != START
    ):
        raise ValueError("Unexpected prehistory")
    return result


def series(p: Market, v: Surface, previous_weeks: list[Pair]) -> dict:
    if len(previous_weeks) not in (0, MEMORY) or any(
        first.stamp != later.stamp
        or not np.array_equal(first.pnl, later.pnl)
        or not np.array_equal(first.lost, later.lost)
        for first, later in previous_weeks
    ):
        raise ValueError("Invalid training history")
    rows = {mode: [] for mode in MODES}
    history = [[pair[i] for pair in previous_weeks] for i in range(2)]
    realized = []
    losses = []
    for w in range(p.days // 7):
        stamp = p.first + w * WEEK
        offers = baskets(p, w)
        contexts = [context(p, v, w, d) for d in (0, 24)]
        for mode in MODES:
            idx = int(mode == "late")
            target, decision = choose(history[idx], stamp, contexts[idx], offers, mode)
            rows[mode].append(
                {
                    **decision,
                    "stamp": stamp,
                    "desired": {
                        p.names[int(i)]: float(target[i])
                        for i in np.flatnonzero(target)
                    },
                }
            )
        payout, lost = labels(p, w, offers)
        losses.append(lost.tolist())
        realized.append(payout.tolist())
        for i in range(2):
            history[i].append(Record(stamp, contexts[i], payout, lost))
            history[i] = history[i][-MEMORY:]
    return {"choices": rows, "labels": realized, "losses": losses}


def positions(p: Market, rows: list[dict]) -> np.ndarray:
    if len(rows) * 7 != p.days:
        raise ValueError("Incomplete targets")
    index = {k: i for i, k in enumerate(p.names)}
    intent = np.zeros((len(rows), len(index)))
    for i, r in enumerate(rows):
        if r["stamp"] != p.first + i * WEEK:
            raise ValueError("Changed trade date")
        for sym, w in r["desired"].items():
            intent[i, index[sym]] = w
    if (intent < 0).any() or (intent > 0.5).any() or (intent.sum(1) > 1).any():
        raise ValueError("Invalid exposure")
    return np.repeat(intent, 7, axis=0)


def evaluate(p: Market, v: Surface, warm: list[Pair]) -> dict:
    flows = series(p, v, warm)
    books = {}
    other = {}
    marks = previous(p)
    for mode in (*MODES, "settled"):
        target = positions(p, flows["choices"]["index" if mode == "settled" else mode])
        clock = "settled" if mode == "settled" else "mondays"
        for key in ("base", "stress"):
            item = replay(p, target, key, clock, marks)
            if mode == "index":
                books[key] = item
            else:
                other[mode + ("_stress" if key == "stress" else "")] = item
    pay = np.asarray(flows["labels"])
    n = len(pay)
    threshold = float(WEEKLY_PROFIT_TARGET)
    hit = (pay >= threshold) & ~np.asarray(flows["losses"])
    return {
        **flows,
        "ledgers": books,
        "secondary": other,
        "block_weeks": n,
        "price_gap": paired(books["base"], other["price"]),
        "hindsight": {
            name: int(hit[:, i].any(axis=1).sum())
            for i, name in enumerate(("base", "stress"))
        },
    }


def protocol(root: Path) -> dict:
    code = sources()
    for prefix, names in (
        ("barrier", ("data", "signals", "grid", "mix")),
        ("breadth", ("data", "features", "model", "search", "cash", "study")),
        ("funding", ("data", "signals", "study")),
        ("network", ("data", "book")),
        ("experts", ("data", "votes", "book")),
        ("options", ("data", "policy", "study")),
    ):
        for suffix in names:
            module = f"research_{prefix}_{suffix}"
            code[module] = digest(Path(__file__).with_name(module + ".py"))
    return {
        "code": code,
        "calendar": [EARLY, START, END],
        "index": verified(root / "index.npz"),
        "spot": verified(root / "bitget.npz"),
        "warm": [
            verified(root.resolve().parent.parent / "data" / f"y{i}.npz")
            for i in (1, 2)
        ],
        "goal": WEEKLY_CONTINUATION_PERCENT,
        "baskets": list(BASKETS),
        "markets": list(SAMPLES),
        "primary": "index",
        "symbols": list(NAMES),
        "modes": list(MODES),
    }


def register(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("New results required")
    f = out / "protocol.json"
    write(f, protocol(root))
    write(out / "lock.json", {"digest": digest(f)})


def run(root: Path, out: Path, tag: str) -> None:
    if tag not in SAMPLES:
        raise ValueError("Unregistered sample")
    f = out / "protocol.json"
    if json.loads((out / "lock.json").read_bytes()) != {
        "digest": digest(f)
    } or json.loads(f.read_bytes()) != protocol(root):
        raise ValueError("Changed configuration or prehistory")
    file = out / (tag + ".json")
    if file.exists():
        raise FileExistsError("Results already exist")
    p = sample(root, tag)
    v = load_index(root)
    history = [] if tag == "earlier" else seed(root, v)
    tape = (
        root / "bitget.npz"
        if tag == "bitget"
        else root.resolve().parent.parent
        / "experts"
        / "data"
        / (("test" if tag == "kucoin" else tag) + ".npz")
    )
    write(
        file,
        {
            "data": verified(tape),
            "protocol": digest(f),
            "market": tag,
            "symbols": list(p.names),
            "primary": "index",
            **evaluate(p, v, history),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", *SAMPLES))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.step == "register":
        register(args.data, args.out)
    else:
        run(args.data, args.out, args.step)
