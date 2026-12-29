"""Predefined OKX execution sensitivities and calibration of actual entries.

This secondary audit replays the primary run and requires identical profiles.
All alternative accounts follow the exact same 'analog' decisions. Only
execution terms can change. The upper envelope of two snapshots is a
retrospective diagnostic and is never used to fit, filter or rank an asset.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from decimal import ROUND_CEILING
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash, write_rows
from research_launch_day_trade import BASE
from research_launch_holdout_data import _file
from research_launch_okx_book import POLICIES, Account
from research_launch_okx_paths import load_history
from research_launch_okx_source import sha
from research_launch_okx_study import replay
from research_launch_panel import safe_npz

TERMS_PIN = "5b3b3f0b662ad4e35a643e16348ecd416bef8c8be0f2bd88fb9186858eacd443"


def strict_grids(names, grids):
    p = Path(__file__).with_name("launch_okx_terms.json")
    raw = _read(_file(p), 60000).replace(b"\r\n", b"\n")
    if sha(raw) != TERMS_PIN:
        raise ValueError("unexpected later snapshot")
    terms = json.loads(raw, object_pairs_hook=_object)
    if set(names) != set(terms):
        raise ValueError("snapshot name mismatch")
    out = []
    for name, g in zip(names, grids, strict=True):
        lot, minimum, _ = terms[name]
        if D(lot) != g.lot:
            raise ValueError("nonconstant quantity increment")
        n = int((D(minimum) / g.lot).to_integral_value(rounding=ROUND_CEILING))
        out.append(replace(g, minimum=max(n, g.minimum)))
    return tuple(out)


class TickAudit(Account):
    def __init__(self, policy, names, grids):
        super().__init__(policy, names, grids)
        self.events: list[dict] = []

    def step(self, q, desired, frame: np.ndarray, *, last: bool = False):
        super().step(q, desired, frame, last=last)
        # Evaluate only after the whole hour was processed on its old terms.
        # The exact switch time is not documented. This is evidence of finer
        # price precision, not an inference about the allowed minimum size.
        data = frame[:, :, :4]
        ticks = np.array([float(g.tick) for g in self.grids])
        z = data / ticks[None, :, None]
        fractional = np.abs(z - np.rint(z)) > np.maximum(1e-6, 8 * np.spacing(z))
        active = frame[:, :, 6] > 0
        candidates = np.flatnonzero((fractional & active[:, :, None]).any((0, 2)))
        if not len(candidates):
            return
        grid = list(self.grids)
        for j in candidates:
            g = grid[j]
            values = [D(str(float(x))) for x in data[active[:, j], j].flatten()]
            proposed = g.tick
            while any(v % proposed for v in values):
                proposed /= 10
                if proposed < D("1e-16"):
                    raise ValueError("implausible tick size")
            grid[j] = replace(g, tick=proposed)
            self.events.append(
                {
                    "symbol": self.names[j] + "-USDT",
                    "after": self.next,
                    "msk": stamp(self.next),
                    "before": str(g.tick),
                    "applied": str(proposed),
                }
            )
        self.grids = tuple(grid)


def alternatives(names, grids):
    books = {k: Account("analog", names, grids) for k in ("free", "fee_only", "delay")}
    books["free"].costs = replace(BASE, fee=0.0, impact=0.0)
    books["fee_only"].costs = replace(BASE, impact=0.0)
    books["delay"].costs = replace(BASE, lag=3)
    books["minimum"] = Account("analog", names, strict_grids(names, grids))
    books["ticks"] = TickAudit("analog", names, grids)
    return books


def audit_trades(b: Account, z: dict):
    """Do not interpret unfilled orders as losses in the win rate."""
    n = len(b.names)
    keys = z["tick"].astype(np.int64) * n + z["asset"]
    if np.any(np.diff(keys) <= 0):
        raise ValueError("unsorted forecast panel")
    i = np.array(
        [q["tick"] * n + b.names.index(q["symbol"][:-5]) for q in b.orders],
        dtype=np.int64,
    )
    j = np.searchsorted(keys, i)
    if (j >= len(keys)).any() or (keys[j] != i).any():
        raise ValueError("order without prediction")
    wins = {q["order"]: int(q["pnl"] > 0.0) for q in b.deals}
    flags = np.array([q["order"] in wins for q in b.orders], dtype=bool)
    win = np.array([wins.get(q["order"], 0) for q in b.orders])
    amount = np.array([q["reserve"] for q in b.orders])
    p = z["p_win"][j]
    valid = flags & np.isfinite(p)
    pf = z["p_fill"][j]
    usable = np.isfinite(pf)
    exp = z["expected"][j]

    def mean(x):
        return float(x.mean()) if x.size else None

    return {
        "orders": len(i),
        "p_count": int(valid.sum()),
        "actual_wins": int(win.sum()),
        "predicted_win": mean(p[valid]),
        "actual_win": mean(win[valid]),
        "win_brier": mean((p[valid] - win[valid]) ** 2),
        "predicted_fill": mean(pf[usable]),
        "actual_fill": mean(flags[usable]),
        "estimated_orders": int(np.isfinite(exp).sum()),
        "predicted_pnl": float(amount @ exp)
        if len(i) and np.isfinite(exp).all()
        else None,
        "actual_pnl": b.summary()["pnl"],
    }


def check(cache: Path, receipt: Path, base: Path, target: Path):
    src = _root(base.parent, base.name)
    out = _root(target.parent, target.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("new directory required")
    path = _file(src / "summary.json")
    info = json.loads(_read(path, 300_000), object_pairs_hook=_object)
    for k in ("forecasts.npz", "equity.npz", "sources.json", "training.npz"):
        if file_hash(src / k) != info["sha256"][k]:
            raise ValueError("changed primary table")
    names, grids, raw, ledger = load_history(cache, receipt)
    if ledger != json.loads(
        _read(_file(src / "sources.json"), 3_000_000), object_pairs_hook=_object
    ):
        raise ValueError("different source receipts")
    extra = alternatives(names, grids)
    run = replay(names, grids, raw, extra=extra)
    for label, data in (("forecasts", run.scores), ("training", run.history)):
        with np.load(src / (label + ".npz"), allow_pickle=False) as f:
            if tuple(f["names"]) != names or not all(
                np.array_equal(f[k], v, equal_nan=True) for k, v in data.items()
            ):
                raise ArithmeticError("baseline predictors changed")
    with np.load(src / "equity.npz", allow_pickle=False) as f:
        for k in POLICIES:
            if run.books[k].summary() != info["accounts"][k] or not np.array_equal(
                f[k], run.books[k].curve
            ):
                raise ArithmeticError("baseline cash flow changed")
    out.mkdir(exist_ok=True, parents=True)
    for field in ("orders", "days", "deals", "fills"):
        rows = [{**z, "policy": k} for k, b in extra.items() for z in getattr(b, field)]
        write_rows(
            out / (field + ".csv"), rows, tuple(rows[0]) if rows else ("policy",)
        )
    safe_npz(out / "equity.npz", **{k: np.array(b.curve) for k, b in extra.items()})
    ticks = extra["ticks"]
    if not isinstance(ticks, TickAudit):
        raise TypeError("tick audit required")
    summary = {
        "baseline": file_hash(path),
        "terms": TERMS_PIN,
        "events": ticks.events,
        "calibration": {k: audit_trades(b, run.scores) for k, b in run.books.items()},
        "accounts": {k: b.summary() for k, b in extra.items()},
        "sha256": {p.name: file_hash(p) for p in sorted(out.iterdir())},
    }
    _save(out / "audit.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "receipt", "base", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    doc = check(a.cache, a.receipt, a.base, a.output)
    for k, s in doc["accounts"].items():
        print(k, s["orders"], s["bought"], s["final"], s["hit"])
    print(doc["calibration"]["analog"])


if __name__ == "__main__":
    main()
