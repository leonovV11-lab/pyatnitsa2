"""Isolate one predeclared risk change. Never feed hindsight into selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import research_launch_data as raw
from research_launch_carry_book import Book, Holding
from research_launch_carry_fills import Fill, proceeds, quantity, sale
from research_launch_carry_market import SAMPLES, history
from research_launch_carry_rank import HOURS, History, screened
from research_launch_carry_study import account
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_day_trade import SCALE
from research_launch_holdout_data import _file
from research_launch_panel import safe_npz


class Watch(Book):
    def __init__(self, policy: str, start: int, trim: bool):
        if policy not in ("carry", "screened"):
            raise ValueError("requires a daily roster")
        super().__init__(policy, start)
        self.trim = trim
        self.pending: dict[int, int] = {}
        self.notices: list[dict] = []
        self.daily_risk: list[dict] = []
        self.largest = 0.0
        self.today = 0.0
        self.when: int | None = None
        self.owner = ""
        self.above = 0
        self.crossings = 0
        self.peak_time: int | None = None
        self.peak_symbol = ""

    def _plan(self, r, last):
        # Reserve first. Neither an order to trim nor a pending full sale
        # can be used to fund a simultaneous buy.
        planned, orders = super()._plan(r, last)
        if not self.trim:
            return planned, orders
        nav = self.curve[-1]
        for i, p in self.held.items():
            if p.exit:
                self.pending.pop(i, None)
                continue
            if i in self.pending:
                continue
            value = proceeds(p.remain, p.mark, self.costs)
            excess = value - 0.1 * nav
            if excess < self.costs.minimum:
                continue
            count = min(p.remain - 1, quantity(excess / (p.mark * self.costs.sell)))
            if count <= 0:
                continue
            p.notice = r.tick
            self.pending[i] = count
            self.notices.append(
                {
                    "symbol": r.names[i],
                    "tick": r.tick,
                    "msk": stamp(r.tick),
                    "order": p.order,
                    "units": p.remain / SCALE,
                    "mark_price": p.mark,
                    "last_tick": p.seen,
                    "nav": nav,
                    "marked": value,
                    "weight": value / nav,
                    "excess": excess,
                    "lots": count,
                }
            )
        return planned, orders

    def _sell_bar(self, i: int, p: Holding, row: np.ndarray, end: int):
        if p.exit:
            super()._sell_bar(i, p, row, end)
        elif i in self.pending:
            amount = self.pending[i]
            if amount >= p.remain:
                raise ArithmeticError("invalid excess order")
            f = sale(amount, row, self.costs)
            if f.lots:
                self._reduce(i, p, end, f, "excess")
                if amount > f.lots:
                    self.pending[i] = amount - f.lots
                else:
                    del self.pending[i]

    def _reduce(self, i: int, p: Holding, end: int, f: Fill, reason: str):
        super()._reduce(i, p, end, f, reason)
        if not p.remain:
            self.pending.pop(i, None)

    def _mark(self, end: int):
        super()._mark(end)
        nav = self.curve[-1]
        maximum = 0.0
        for i, p in self.held.items():
            weight = proceeds(p.remain, p.mark, self.costs) / nav
            maximum = max(maximum, weight)
            if weight > self.today:
                self.today = weight
                self.owner = self.names[i]
                self.when = end
            if weight > self.largest:
                self.largest = weight
                self.peak_time = end
                self.peak_symbol = self.names[i]
        self.above += int(maximum > 0.1)
        self.crossings += int(maximum > 0.1)
        if (end - self.start) % DAY == 0:
            self.daily_risk.append(
                {
                    "date": stamp(end - DAY)[:10],
                    "peak": self.today,
                    "at": stamp(self.when) if self.when else "",
                    "symbol": self.owner,
                    "above": self.above,
                    "closing": maximum,
                }
            )
            self.today = 0.0
            self.when = None
            self.owner = ""
            self.above = 0


def dominates(new, base):
    a = [new[k] - base[k] for k in ("final", "drawdown", "hit")]
    return all(d >= -1e-10 for d in a) and any(d > 1e-10 for d in a)


def describe(b: Watch):
    if b.pending or len(b.daily_risk) != len(b.days):
        raise ArithmeticError("exposure ledger incomplete")
    trades = [f for f in b.fills if f["reason"] == "excess"]
    return {
        "account": account(b),
        "peak": b.largest,
        "at": stamp(b.peak_time) if b.peak_time else None,
        "symbol": b.peak_symbol,
        "above": b.crossings,
        "trims": len(b.notices),
        "parts": len(trades),
        "volume": sum(f["gross"] for f in trades),
        "cost": sum(f["impact"] + f["fee"] for f in trades),
    }


def measure(
    key: str,
    cache: Path,
    results: Path,
    output: Path,
    recent: Path | None,
    *,
    online=False,
):
    span = SAMPLES[key]
    base = _root(results, key)
    target = _root(output, key)
    if target.exists() and any(target.iterdir()):
        raise ValueError("new results folder required")
    doc = raw._read_json(_file(base / "summary.json"))
    if file_hash(base / "sources.json") != doc["sha256"]["sources.json"]:
        raise ValueError("source receipt mismatch")
    src = raw._read_json(_file(base / "sources.json"))
    books = {
        k + ("_trim" if trim else ""): Watch(k, span.start, trim)
        for k in ("carry", "screened")
        for trim in (False, True)
    }
    ledger = {}
    names, bars = history(key, cache, recent, ledger, online=online)
    state = History(names)
    for t, frame in bars:
        if t >= span.start:
            view = state.snapshot(t)
            clean = screened(view)
            for b in books.values():
                b.step(
                    view if b.policy == "carry" else clean,
                    frame,
                    last=t + HOURS == span.stop,
                )
        state.observe(t, frame)
    if src != ledger:
        raise ArithmeticError("inputs changed")
    reports = {k: describe(b) for k, b in books.items()}
    for k in ("carry", "screened"):
        if reports[k]["account"] != doc["accounts"][k]:
            raise ArithmeticError("unadjusted account did not reproduce")
        reports[k + "_trim"]["better"] = dominates(
            reports[k + "_trim"]["account"], reports[k]["account"]
        )
    target.mkdir(exist_ok=True, parents=True)
    for field in ("notices", "daily_risk", "days", "deals", "fills", "orders"):
        rows = [
            {"variant": name, **row}
            for name, b in books.items()
            if b.trim or field == "daily_risk"
            for row in getattr(b, field)
        ]
        write_rows(
            target / (field + ".csv"), rows, tuple(rows[0]) if rows else ("variant",)
        )
    safe_npz(
        target / "equity.npz",
        **{name: np.asarray(b.curve) for name, b in books.items() if b.trim},
    )
    _save(
        target / "exposure.json",
        {
            "series": key,
            "baseline": file_hash(base / "summary.json"),
            "reports": reports,
            "sha256": {f.name: file_hash(f) for f in sorted(target.iterdir())},
        },
    )
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=tuple(SAMPLES))
    p.add_argument("cache", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--recent", type=Path)
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    reports = measure(
        args.series,
        args.cache,
        args.results,
        args.output,
        args.recent,
        online=args.online,
    )
    for k, r in reports.items():
        a = r["account"]
        print(
            k,
            a["final"],
            a["drawdown"],
            a["hit"],
            r["peak"],
            r["trims"],
            r.get("better"),
        )


if __name__ == "__main__":
    main()
