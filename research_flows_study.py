"""Evaluate ETF influence, portfolio risk and trading restrictions using one spot wallet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_experts_book import Account
from research_experts_data import Market, previous
from research_flows_data import NAMES, SAMPLES, WEEK, Flow, load_flows, sample
from research_flows_policy import MODES, order
from research_joint_data import END, TEST
from research_joint_liquidity import constrained
from research_joint_study import sensitivity
from research_options_data import verified
from research_relay_study import digest, sources, write
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

LENGTHS = (4, 13)
SEED = 163119
CASES = ("base", "stress")


def gap(b: dict, other: dict, length: int) -> dict:
    """Compare two portfolios on exactly the same contiguous circular calendar blocks."""
    rows = b["weeks"]
    total = len(rows)
    stamps = [r["start"] for r in rows]
    if (
        length not in LENGTHS
        or total < length
        or stamps != [w["start"] for w in other["weeks"]]
        or any(t != stamps[0] + i * WEEK for i, t in enumerate(stamps))
    ):
        raise ValueError("Invalid comparison weeks")
    values = np.array([[w["ratio"] + 1.0 for w in t["weeks"]] for t in (b, other)])
    hits = np.array([[bool(w["hit"]) for w in t["weeks"]] for t in (b, other)])
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid weekly returns")
    start = np.random.default_rng(SEED).integers(
        0, total, (10000, (total + length - 1) // length, 1)
    )
    indexes = ((start + np.arange(length)) % total).reshape(len(start), -1)[:, :total]
    a, c = np.prod(values, axis=1) ** (1 / total)
    p, q = hits.mean(axis=1)
    g, h = np.prod(values[:, indexes], axis=-1) ** (1 / total)
    j, k = hits[:, indexes].mean(axis=-1)
    return {
        "geo": float(a - c),
        "hit": float(p - q),
        "geo_interval": np.quantile(g - h, [0.025, 0.5, 0.975]).tolist(),
        "hit_interval": np.quantile(j - k, [0.025, 0.5, 0.975]).tolist(),
    }


def evaluate(p: Market, v: Flow) -> dict:
    marks = previous(p)
    books = {}
    other = {}
    decisions = {}
    for mode in MODES:
        for key in CASES:
            target = np.zeros((p.days, len(p.names)))
            path = Account()
            action = []
            for w in range(p.days // 7):
                weights, record = order(p, v, w, [float(BUDGET), *path.daily], mode)
                target[w * 7] = weights
                action.append({"equity": float(path.nav), **record})
                constrained(p, target, key, path, *marks, w)
            b = sensitivity(p, target, key, marks, BUDGET, limited=True)
            if path.weeks != b["weeks"] or path.daily != b["daily"]:
                raise ArithmeticError("Equity history changed in replay")
            name = (
                key
                if mode == "primary"
                else mode + ("_stress" if key == "stress" else "")
            )
            decisions[name] = action
            if mode == "primary":
                books[key] = b
            else:
                other[name] = b
    gaps = {
        key: {
            str(length): gap(
                books[key], other["plain" if key == "base" else "plain_stress"], length
            )
            for length in LENGTHS
        }
        for key in CASES
    }
    return {"ledgers": books, "secondary": other, "decisions": decisions, "gaps": gaps}


def protocol(root: Path) -> dict:
    code = sources()
    for prefix, names in (
        ("barrier", ("data", "signals", "grid", "mix")),
        ("breadth", ("data", "features", "model", "search", "cash")),
        ("network", ("data", "book")),
        ("experts", ("data", "votes", "book")),
        ("options", ("data", "policy")),
        ("joint", ("data", "policy", "liquidity", "study")),
        ("flows", ("data", "policy", "study")),
    ):
        for suffix in names:
            module = f"research_{prefix}_{suffix}"
            code[module] = digest(Path(__file__).with_name(module + ".py"))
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
        "data": {s: verified(root / s) for s in ("funds.npz", "bitstamp.npz")},
        "primary": "primary",
        "first": TEST,
        "end": END,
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


def additional(root: Path, out: Path) -> dict:
    if not (out / "bitstamp.json").is_file():
        raise ValueError("Primary market required first")
    f = out / "protocol.json"
    if json.loads((out / "lock.json").read_bytes()) != {
        "digest": digest(f)
    } or json.loads(f.read_bytes()) != protocol(root):
        raise ValueError("Changed inputs or strategy")
    folder = root.resolve().parent.parent
    files = (
        "experts/data/earlier.npz",
        "experts/data/wide.npz",
        "joint/data/extension.npz",
    )
    return {
        "protocol": digest(f),
        "initial_result": digest(out / "bitstamp.json"),
        "data": {name: verified(folder / name) for name in files},
    }


def freeze(root: Path, out: Path) -> None:
    write(out / "mirrors.json", additional(root, out))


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
    anchors = {}
    if tag != "bitstamp":
        locked = additional(root, out)
        if json.loads((out / "mirrors.json").read_bytes()) != locked:
            raise ValueError("Changed comparison panels or primary result")
        anchors = locked["data"]
    p = sample(root, tag)
    write(
        result,
        {
            "protocol": digest(f),
            "market": p.venue,
            "symbols": list(p.names),
            "additional": anchors,
            "primary": "primary",
            "currency": "USD" if tag == "bitstamp" else "USDT",
            **evaluate(p, load_flows(root)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", "freeze", *SAMPLES))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.step == "register":
        register(args.data, args.out)
    elif args.step == "freeze":
        freeze(args.data, args.out)
    else:
        run(args.data, args.out, args.step)
