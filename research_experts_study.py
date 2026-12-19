"""An online spot portfolio, locked before execution. No retrospective parameter selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from research_experts_book import replay
from research_experts_data import PERIODS, Market, load, previous, verify
from research_experts_votes import MIXES, NAMES, advice, combine, weights
from research_relay_study import digest, sources, write
from weekly_goal import WEEKLY_CONTINUATION_PERCENT


def netting(views: dict[str, np.ndarray], fractions: np.ndarray) -> dict:
    """Opposing changes in target fractions before portfolio limits or actual trades."""
    total = np.zeros_like(views["core"])
    absolute = 0.0
    for i, k in enumerate(NAMES):
        part = views[k] * fractions[:, i, None]
        total += part
        absolute += float(np.abs(np.diff(part, axis=0, prepend=0.0)).sum())
    netted = float(np.abs(np.diff(total, axis=0, prepend=0.0)).sum())
    if netted > absolute + 1e-8:
        raise ArithmeticError("Invalid portfolio turnover")
    return {
        "absolute": absolute,
        "netted": netted,
        "opposing": max(0.0, (absolute - netted) / 2),
    }


def evaluate(p: Market) -> dict:
    daily = advice(p)
    observed = previous(p)
    result = {}
    other = {}
    orders = {}
    offsets = {}
    activity = {}
    for case in ("base", "stress"):
        suffix = "" if case == "base" else "_stress"
        separate = []
        for k in NAMES:
            b = replay(p, daily[k], case, k, observed)
            separate.append([b["weeks"][0]["start_nav"], *b["daily"]])
            other[k + suffix] = b
        nav = np.asarray(separate, dtype=float).T
        coefficients = 0.6 * weights(nav)[:, : len(NAMES)]
        coefficients[:, 0] += 0.4
        offsets[case] = netting(daily, coefficients)
        adaptive = combine(p, daily, nav, "adaptive")
        orders[case] = [
            {
                "experts": q.tolist(),
                "desired": {
                    p.names[int(i)]: float(row[i]) for i in np.flatnonzero(row)
                },
            }
            for q, row in zip(coefficients, adaptive, strict=True)
        ]
        for mode in MIXES:
            target = (
                combine(p, daily, nav, mode)
                if mode in ("equal", "no_groups")
                else adaptive
            )
            b = replay(p, target, case, mode, observed)
            if mode == "adaptive":
                result[case] = b
            else:
                other[mode + suffix] = b
    for label, book in {**result, **other}.items():
        trades = book["trades"]
        paid = math.fsum(t["debit"] for t in trades)
        proceeds = math.fsum(t["credit"] for t in trades)
        activity[label] = {
            "bought": paid,
            "sold": proceeds,
            "friction": book["summary"]["cost"],
        }
        if not math.isclose(proceeds - paid, book["summary"]["net"], abs_tol=1.0e-7):
            raise ValueError("Cash mismatch")
    return {
        "ledgers": result,
        "secondary": other,
        "targets": orders,
        "netting": offsets,
        "turnover": activity,
    }


def protocol(root: Path) -> dict:
    code = sources()
    for part in (
        "experts_data",
        "experts_book",
        "experts_votes",
        "experts_study",
        "network_data",
        "network_book",
        "breadth_cash",
    ):
        module = "research_" + part
        code[module] = digest(Path(__file__).with_name(module + ".py"))
    return {
        "code": code,
        "calendar": {k: list(v) for k, v in PERIODS.items()},
        "data": verify(root, "test"),
        "symbols": list(load(root, "test").names),
        "experts": list(NAMES),
        "modes": list(MIXES),
        "primary": "adaptive",
        "goal": WEEKLY_CONTINUATION_PERCENT,
    }


def register(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("New results required")
    f = out / "protocol.json"
    write(f, protocol(root))
    write(out / "lock.json", {"digest": digest(f)})


def run(root: Path, out: Path, tag: str):
    file = out / "protocol.json"
    cfg = json.loads(file.read_bytes())
    if json.loads((out / "lock.json").read_bytes()) != {
        "digest": digest(file)
    } or cfg != protocol(root):
        raise ValueError("Changed rules or primary sample")
    ref = out / (tag + ".json")
    if ref.exists():
        raise FileExistsError("Results already exist")
    p = load(root, tag)
    if tag == "mirror" and list(p.names) != cfg["symbols"]:
        raise ValueError("Replication cohort changed")
    if tag in ("wide", "earlier") and not set(cfg["symbols"]).issubset(p.names):
        raise ValueError("Unexpected universe")
    write(
        ref,
        {
            "protocol": digest(file),
            "data": verify(root, tag),
            "primary": cfg["primary"],
            "market": tag,
            "symbols": list(p.names),
            **evaluate(p),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", *PERIODS))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.step == "register":
        register(args.data, args.out)
    else:
        run(args.data, args.out, args.step)
