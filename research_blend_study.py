"""Cross-strategy weight sweep. A linear upper comparison, not a reconstruction of actual trades."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from research_blend_grid import (
    CASES,
    STEPS,
    UNIT,
    Panel,
    evaluate,
    hindsight,
    quantize,
    search,
)
from research_relay_study import digest, write
from research_spot_portfolio import midnight
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

FILES = {
    "relay": "official/final.json",
    "rotation": "official/rotation.json",
    "barrier": "venue/official/final.json",
    "breadth": "breadth/official/final.json",
    "events": "events/official/final.json",
    "network": "network/official/final.json",
    "allocation": "allocation/official/final.json",
    "experts": "experts/official/test.json",
    "funding": "funding/official/final.json",
    "options": "options/official/bitget.json",
}
START = midnight("2024-12-30")
WEEK = 7 * 86400
SPLIT = 52
LENGTH = 100


def books(root: Path) -> dict:
    result = {}
    for name, file in FILES.items():
        records = json.loads((root / file).read_bytes())["ledgers"]
        if name == "rotation":
            records = records["defensive"]
        result[name] = {k: {"weeks": records[k]["weeks"]} for k in CASES}
    return result


def near(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=1.0e-9, rel_tol=1.0e-9)


def panel(data: dict, first: int, end: int) -> Panel:
    if set(data) != set(FILES) or not 0 <= first < end <= LENGTH:
        raise ValueError("Incomplete market collection or dates")
    n = end - first
    a = np.zeros((len(CASES), len(FILES) + 1, n), dtype=np.int64)
    bad = np.zeros_like(a, dtype=bool)
    start, stop = START + first * WEEK, START + end * WEEK
    for j, key in enumerate(FILES):
        for i, k in enumerate(CASES):
            group = data[key][k]["weeks"]
            subset = [w for w in group if start <= w["start"] < stop]
            if [r["start"] for r in subset] != list(range(start, stop, WEEK)):
                raise ValueError("Omitted, unordered or duplicate week")
            old = None
            for t, w in enumerate(subset):
                before, after, net, ratio = (
                    w[z] for z in ("start_nav", "end_nav", "net", "ratio")
                )
                if (
                    not all(math.isfinite(x) for x in (before, after, net, ratio))
                    or min(before, after) < 0
                    or (old is not None and not near(before, old))
                    or not near(after, before + net)
                    or not near(ratio, net / before if before else 0)
                    or (not before and after)
                ):
                    raise ValueError(
                        "Unexpected change in portfolio or normalized return"
                    )
                old = after
                a[i, j, t] = quantize(ratio)
                bad[i, j, t] = bool(
                    w.get("stale")
                    or w.get("lost")
                    or w.get("uncertain")
                    or (ratio >= WEEKLY_CONTINUATION_PERCENT / 100 and not w["hit"])
                )
    return Panel(a, bad)


def inputs(root: Path, full: bool) -> Panel:
    return panel(books(root), 0, LENGTH if full else SPLIT)


def signature(p: Panel) -> str:
    h = hashlib.sha256()
    h.update(str(p.shape).encode("ascii"))
    h.update(p.returns.astype("<i8").tobytes())
    h.update(p.bad.tobytes())
    return h.hexdigest()


def protocol(p: Panel) -> dict:
    if p.shape != (len(FILES) + 1, SPLIT):
        raise ValueError("The selection calendar is fixed")
    source = {
        k: digest(Path(__file__).with_name(k + ".py"))
        for k in (
            "weekly_goal",
            "research_spot_portfolio",
            "research_relay_study",
            "research_blend_grid",
            "research_blend_study",
        )
    }
    return {
        "series": [*FILES, "cash"],
        "input": signature(p),
        "first": START,
        "selection": SPLIT,
        "full": LENGTH,
        "steps": STEPS,
        "unit": UNIT,
        "code": source,
        "goal": WEEKLY_CONTINUATION_PERCENT,
    }


def develop(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a new folder")
    p = inputs(root, False)
    write(out / "protocol.json", protocol(p))
    outcome = search(p, STEPS)
    write(out / "choice.json", outcome)
    write(
        out / "lock.json",
        {
            "choice": digest(out / "choice.json"),
            "protocol": digest(out / "protocol.json"),
        },
    )


def locked(root: Path, out: Path) -> dict:
    cfg = out / "protocol.json"
    f = out / "choice.json"
    if json.loads((out / "lock.json").read_bytes()) != {
        "choice": digest(f),
        "protocol": digest(cfg),
    }:
        raise ValueError("Changed weights or protocol")
    p = inputs(root, False)
    if json.loads(cfg.read_bytes()) != protocol(p):
        raise ValueError("Different training weeks or methodology")
    choice = json.loads(f.read_bytes())
    w = choice["weights"]
    if (
        choice["steps"] != STEPS
        or sum(w) != STEPS
        or choice["tested"] != math.comb(STEPS + len(FILES), len(FILES))
        or evaluate(p, w) != choice["result"]
    ):
        raise ValueError("Invalid portfolio or result")
    return choice


def test(root: Path, out: Path) -> None:
    choice = locked(root, out)
    all_weeks = inputs(root, True)
    p = Panel(all_weeks.returns[:, :, SPLIT:], all_weeks.bad[:, :, SPLIT:])
    train = Panel(all_weeks.returns[:, :, :SPLIT], all_weeks.bad[:, :, :SPLIT])
    if protocol(train) != json.loads((out / "protocol.json").read_bytes()):
        raise ValueError("Changed first segment")
    result = {
        "input": signature(all_weeks),
        "selection": digest(out / "lock.json"),
        "weights": choice["weights"],
        "winner": evaluate(p, choice["weights"]),
        "equal": evaluate(p, [1] * len(FILES) + [0]),
        "wallet": evaluate(p, [0] * len(FILES) + [1]),
        "ceiling": hindsight(all_weeks),
        "later_ceiling": hindsight(p),
    }
    write(out / "final.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"development": develop, "test": test}
    parser.add_argument("step", choices=steps)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    steps[args.step](args.root, args.out)


if __name__ == "__main__":
    main()
