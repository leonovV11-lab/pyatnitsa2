"""Prespecified paired comparisons, absolute cash threshold and liquidity-matched controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_experts_data import Market, previous
from research_joint_data import END, TEST
from research_joint_study import sensitivity
from research_options_data import verified
from research_pairwise_book import CASES, Week, inputs, outcome, replay
from research_pairwise_data import NAMES, PERIOD, SAMPLES, START, WEEK, sample, train
from research_pairwise_model import (
    CONTROLS,
    MODES,
    Fact,
    choose,
    features,
    fit,
    observe,
)
from research_relay_study import digest, sources, write
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_CONTINUATION_PERCENT


def seed(p: Market, controls: int) -> list[Fact]:
    if p.first != START or p.days != PERIOD * 7:
        raise ValueError("Wrong training calendar")
    data = []
    for w, (q, marks) in enumerate(inputs(p)):
        v = features(p, w)
        data.append(observe(v, np.minimum(0.25, outcome(q, marks, v.assets)), controls))
    return data


def predict(
    p: Market, periods: list[Week], prior: list[Fact]
) -> tuple[list[dict], dict[str, np.ndarray], np.ndarray]:
    if p.first != TEST or len(periods) != p.days // 7 or len(prior) != PERIOD:
        raise ValueError("Invalid prediction weeks")
    history = prior.copy()
    frozen = fit(history, p.first)
    count = frozen.shape[-1] - 1
    n = len(periods)
    targets = {k: np.zeros((n, len(p.names))) for k in MODES}
    counter = np.full((count, n, 4), -1, dtype=np.int32)
    rows = []
    for w, (q, marks) in enumerate(periods):
        v = features(p, w)
        if q.first != v.stamp or q.names != p.names or not np.shares_memory(p.x, q.x):
            raise ValueError("Changed quote panel")
        weights = fit(history, v.stamp)
        rank, returns = v.x @ weights
        initial = (v.x @ frozen)[:, :, 0]
        chosen = {}
        for mode in MODES:
            a, b = initial if mode == "frozen" else (rank[:, 0], returns[:, 0])
            places = choose(v, a, b, mode)
            ids = v.assets[places]
            targets[mode][w, ids] = 0.5 if mode == "two" else 0.25
            chosen[mode] = [p.names[int(i)] for i in ids]
        for j in range(count):
            ix = choose(v, rank[:, j + 1], returns[:, j + 1], "primary")
            counter[j, w, : len(ix)] = v.assets[ix]
        # Only after all decisions are final may the current week enter the next fit.
        realized = outcome(q, marks, v.assets)
        training = np.minimum(0.25, realized)
        fact = observe(v, training, count)
        rows.append(
            {
                "stamp": v.stamp,
                "start": history[0].stamp,
                "through": history[-1].stamp,
                "names": [p.names[int(i)] for i in v.assets],
                "chosen": chosen,
                "ranking": rank[:, 0].tolist(),
                "forecast": returns[:, 0].tolist(),
                "net": realized.tolist(),
                "training": training.tolist(),
                "pairs": fact.pairs,
            }
        )
        history = [*history[1:], fact]
    return rows, targets, counter


def distinct(counter: np.ndarray) -> int:
    return len(np.unique(np.sort(counter, axis=-1), axis=0)) if len(counter) else 0


def evaluate(p: Market, prior: list[Fact]) -> dict:
    periods = inputs(p)
    rows, targets, counter = predict(p, periods, prior)
    marks = previous(p)
    books = {}
    other = {}
    for mode, target in targets.items():
        for key in CASES:
            if mode == "carry":
                b = sensitivity(
                    p, np.repeat(target, 7, axis=0), key, marks, BUDGET, limited=True
                )
            else:
                b = replay(p, periods, target, key)
            if mode == "primary":
                books[key] = b
            else:
                other[mode + ("_stress" if key == "stress" else "")] = b
    comparisons = []
    for index in counter:
        apply = np.zeros_like(targets["primary"])
        i, k = np.nonzero(index >= 0)
        apply[i, index[i, k]] = 0.25
        comparisons.append(replay(p, periods, apply, "base")["summary"])
    return {
        "ledgers": books,
        "secondary": other,
        "rows": rows,
        "placebo": comparisons,
        "distinct_controls": distinct(counter),
        "development": {
            "weeks": len(prior),
            "pairs": sum(r.pairs for r in prior),
            "assets": sum(r.n for r in prior),
            "first": prior[0].stamp,
            "last": prior[-1].stamp,
        },
    }


def protocol(root: Path) -> dict:
    code = sources()
    for prefix, names in (
        ("barrier", ("data", "signals", "grid", "mix")),
        ("breadth", ("data", "features", "model", "search", "cash")),
        ("network", ("data", "book")),
        ("experts", ("data", "votes", "book")),
        ("options", ("data", "policy")),
        ("joint", ("data", "policy", "liquidity", "study")),
        ("pairwise", ("data", "book", "model", "study")),
    ):
        for suffix in names:
            module = f"research_{prefix}_{suffix}"
            code[module] = digest(Path(__file__).with_name(module + ".py"))
    folder = root.resolve().parent.parent
    files = (
        "experts/data/earlier.npz",
        "experts/data/wide.npz",
        "experts/data/test.npz",
        "joint/data/extension.npz",
    )
    return {
        "source": code,
        "research_notes": {
            f.name: digest(f)
            for f in (
                root.resolve().parent / "plan.md",
                root.resolve().parent / "universe.md",
            )
            if f.exists()
        },
        "data": {
            "bybit.npz": verified(root / "bybit.npz"),
            **{name: verified(folder / name) for name in files},
        },
        "primary": "primary",
        "first": TEST,
        "end": END,
        "start": START,
        "weeks": PERIOD,
        "names": list(NAMES),
        "modes": list(MODES),
        "panels": list(SAMPLES),
        "goal_pct": float(WEEKLY_CONTINUATION_PERCENT),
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
        raise ValueError("Unknown panel")
    f = out / "protocol.json"
    if json.loads((out / "lock.json").read_bytes()) != {
        "digest": digest(f)
    } or json.loads(f.read_bytes()) != protocol(root):
        raise ValueError("Changed inputs or strategy")
    result = out / (tag + ".json")
    if result.exists():
        raise FileExistsError("Output already present")
    if tag != "bybit" and not (out / "bybit.json").exists():
        raise ValueError("Primary panel required first")
    current = seed(train(root), CONTROLS if tag in ("bybit", "wide") else 0)
    p = sample(root, tag)
    if p.first + WEEK * (p.days // 7) != END:
        raise ValueError("Incomplete test period")
    write(
        result,
        {
            "protocol": digest(f),
            "market": p.venue,
            "symbols": list(p.names),
            "primary": "primary",
            **evaluate(p, current),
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
