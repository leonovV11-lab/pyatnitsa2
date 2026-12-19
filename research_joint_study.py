"""Evaluate the frozen pairs of spot baskets and execute one combined position per asset."""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np

from research_experts_book import Account, replay, week_run
from research_experts_data import DAY, Market, previous
from research_joint_data import BURN, EARLY, END, TAIL, TEST, market, test_window
from research_joint_liquidity import constrained
from research_joint_policy import ACTIONS, HISTORY, MODES, assess, library, route
from research_options_data import verified
from research_options_policy import BASKETS
from research_relay_cash import summarize
from research_relay_study import digest, sources, write
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

BUDGETS = (50, 250, 10000)
CASES = ("base", "stress")


def sensitivity(
    p: Market,
    target: np.ndarray,
    key: str,
    marks: tuple[np.ndarray, np.ndarray],
    initial: Decimal,
    limited: bool = False,
) -> dict:
    """Recalculate all fills for a starting budget and optional symmetric turnover limit."""
    if (
        key not in CASES
        or not initial.is_finite()
        or initial <= 0
        or target.shape != (p.days, len(p.names))
        or not np.isfinite(target).all()
        or np.any(target < 0)
        or np.any(target > 0.5)
        or np.any(target.sum(1) > 1)
        or np.any(np.count_nonzero(target, axis=1) > 8)
    ):
        raise ValueError("Invalid budget, targets or costs")
    a = Account(cash=initial, nav=initial, gross=initial)
    for w in range(p.days // 7):
        if limited:
            constrained(p, target, key, a, *marks, w)
        else:
            week_run(p, target, "mondays", key, a, *marks, w)
    a.trades.sort(key=lambda t: (t["entry"], t["symbol"]))
    s = summarize(a.weeks, a.trades, a.daily)
    active = sum(w["exposed"] > 0 for w in a.weeks)
    s.update(
        active=active,
        idle=len(a.weeks) - active,
        flat_hits=sum(
            1 for w in a.weeks if w["hit"] and not (w["open_start"] or w["open_end"])
        ),
        max_positions=a.max_open,
        max_exit_share=a.max_part,
        unknown_volume=a.unknown,
        **{
            name: sum(w[name] for w in a.weeks)
            for name in ("purchases", "sales", "partials", "uncertain")
        },
    )
    if limited:
        s["capped"] = sum(w["capped"] for w in a.weeks)
    net = float(a.cash - initial)
    if (
        a.holdings
        or s["trades"] != sum(w["entries"] for w in a.weeks)
        or any(
            not math.isclose(x, net, abs_tol=1.0e-8)
            for x in (
                s["net"],
                math.fsum(t["net"] for t in a.trades),
                math.fsum(w["realized"] for w in a.weeks),
            )
        )
        or not math.isclose(s["cost"], float(a.costs), abs_tol=1.0e-8)
    ):
        raise ValueError("Unreconciled change in budget or fees")
    return {"summary": s, "weeks": a.weeks, "trades": a.trades, "daily": a.daily}


def windows(book: dict) -> dict:
    """The extra two weeks begin with whatever assets and cash actually remained."""
    n = len(book["weeks"])
    if n <= TAIL or len(book["daily"]) != 7 * n:
        raise ValueError("Incomplete portfolio windows")
    parts = {}
    for key, i, j in (("earlier", 0, n - TAIL), ("extra", n - TAIL, n)):
        rows = book["weeks"][i:j]
        begin, end = rows[0]["start_nav"], rows[-1]["end_nav"]
        nav = np.asarray([begin, *book["daily"][i * 7 : j * 7]])
        peak = np.maximum.accumulate(nav)
        dd = np.divide(peak - nav, peak, where=peak > 0, out=np.zeros_like(nav))
        parts[key] = {
            "begin": begin,
            "end": end,
            "n": j - i,
            "total": end / begin - 1 if begin else 0.0,
            "draw": float(dd.max()),
            "start": rows[0]["start"],
            "until": rows[-1]["start"] + 7 * DAY,
            "open_start": rows[0]["open_start"],
            "open_end": rows[-1]["open_end"],
            "idle": sum(not w["exposed"] for w in rows),
            **{
                k: sum(w[t] for w in rows)
                for k, t in (
                    ("hits", "hit"),
                    ("trades", "entries"),
                    ("lost", "lost"),
                    ("purchases", "purchases"),
                    ("sales", "sales"),
                )
            },
        }
    return parts


def evaluate(p: Market) -> dict:
    m = test_window(p)
    offers = library(p)
    scores = assess(p, offers)
    marks = previous(m)
    specs = {}
    paths = {}
    for mode in MODES:
        weekly, codes = route(scores, offers, BURN, mode)
        specs[mode] = [
            {
                "stamp": m.first + i * 7 * DAY,
                "code": c,
                "desired": {
                    m.names[int(j)]: float(row[j]) for j in np.flatnonzero(row)
                },
            }
            for i, (row, c) in enumerate(zip(weekly, codes, strict=True))
        ]
        paths[mode] = np.repeat(weekly, 7, axis=0)
    paths["majors"] = np.repeat(offers[BURN:, 0], 7, axis=0)
    paths["settled"] = paths["primary"]
    ledgers = {}
    secondary = {}
    for mode, target in paths.items():
        clock = "settled" if mode == "settled" else "mondays"
        for key in CASES:
            result = replay(m, target, key, clock, marks)
            if mode == "primary":
                ledgers[key] = result
            else:
                secondary[mode + ("_stress" if key == "stress" else "")] = result
    for key in CASES:
        secondary["limited" + ("_stress" if key == "stress" else "")] = sensitivity(
            m, paths["primary"], key, marks, BUDGET, limited=True
        )
    budgets = {
        str(b): {
            key: sensitivity(m, paths["primary"], key, marks, Decimal(b))
            for key in CASES
        }
        for b in BUDGETS
    }
    return {
        "history": {
            k: getattr(scores, k).tolist() for k in ("result", "hits", "active", "bad")
        },
        "trace": scores.trace,
        "limited_budgets": {
            str(b): {
                key: sensitivity(
                    m, paths["primary"], key, marks, Decimal(b), limited=True
                )
                for key in CASES
            }
            for b in BUDGETS
        },
        "choices": specs,
        "ledgers": ledgers,
        "secondary": secondary,
        "budgets": budgets,
        "windows": {k: windows(b) for k, b in ledgers.items()},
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
    ):
        for suffix in names:
            module = f"research_{prefix}_{suffix}"
            code[module] = digest(Path(__file__).with_name(module + ".py"))
    folder = root.resolve().parent.parent / "experts" / "data"
    paths = (folder / "earlier.npz", folder / "wide.npz", root / "extension.npz")
    return {
        "source": code,
        "research_notes": {
            f.name: digest(f)
            for f in (
                root.resolve().parent / "plan.md",
                root.resolve().parent / "universe.md",
                root.resolve().parent / "execution.md",
            )
            if f.exists()
        },
        "data": {f.name: verified(f) for f in paths},
        "first": EARLY,
        "test": TEST,
        "end": END,
        "weeks": HISTORY,
        "burn": BURN,
        "basket_names": list(BASKETS),
        "pairs": [list(pair) for pair in ACTIONS],
        "modes": list(MODES),
        "primary": "primary",
        "budgets": list(BUDGETS),
        "goal_pct": float(WEEKLY_CONTINUATION_PERCENT),
    }


def register(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("New results required")
    f = out / "protocol.json"
    write(f, protocol(root))
    write(out / "lock.json", {"digest": digest(f)})


def final_test(root: Path, out: Path) -> None:
    f = out / "protocol.json"
    if json.loads((out / "lock.json").read_bytes()) != {
        "digest": digest(f)
    } or json.loads(f.read_bytes()) != protocol(root):
        raise ValueError("Changed inputs or strategy")
    result = out / "final.json"
    if result.exists():
        raise FileExistsError("Output already present")
    p = market(root)
    write(
        result,
        {
            "protocol": digest(f),
            "market": p.venue,
            "symbols": list(p.names),
            "primary": "primary",
            **evaluate(p),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", "test"))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (register if args.step == "register" else final_test)(args.data, args.out)
