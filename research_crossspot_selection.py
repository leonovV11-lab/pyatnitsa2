"""Independently replay a crossspot result directory, without rereading archives.

python research_crossspot_selection.py RESULT [--legacy-cutoff]

The clock is sampled before each opening. Supplied per-unit liquidation marks
allow exact stress and NAV checks. An aggregate clock alone sometimes determines
only an interval for the value left after sales or for sum(max(cost, mark)).
Those checks are counted separately. This verifies the model's ordering, not
the order in which trades actually occurred within a historical minute.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import floor, isclose, isfinite, ulp
from pathlib import Path

import numpy as np

# Fixed independently from the simulator, in UTC seconds (midnight in Moscow).
START = 1727643600
END = 1732482000
DAY = 86400
IN = 1.0015 * 1.002
OUT = 0.9985 * 0.998
SCALE = 100_000_000
EPS = 1e-8
MODES = ("primary", "ungated")
FILLED = {"stop", "target", "time", "writeoff"}
Marks = dict[str, dict[tuple[int, str], np.ndarray]]


def _rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError("missing or duplicate CSV header")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("incomplete CSV row")
            yield row


def _number(value) -> float:
    x = float(value)
    if not isfinite(x):
        raise ValueError("nonfinite value")
    return x


def _equal(actual, expected, field, *, tol=EPS):
    if not isclose(_number(actual), _number(expected), abs_tol=tol, rel_tol=1e-12):
        raise ValueError(f"{field} differs: {actual} vs {expected}")


@dataclass(slots=True)
class _Idea:
    stamp: int
    asset: str
    turnover: float
    rank: tuple[float, float, str]
    refusal: str
    result: dict


def _ideas(root: Path, cutoff: int):
    previous = (START - 60, "")
    forecasts = _rows(root / "forecasts.csv.gz")
    outcomes = _rows(root / "outcomes.csv.gz")
    for f, o in zip(forecasts, outcomes, strict=True):
        t, name = int(f["stamp"]), f["asset"]
        key = t, name
        if (
            not name
            or not START <= t < END
            or t % 60
            or key <= previous
            or key != (int(o["stamp"]), o["asset"])
        ):
            raise ValueError("unordered, duplicated or unmatched idea")
        previous = key
        score = _number(f["adjusted"]) if f["adjusted"] else -float("inf")
        count, days = int(f["count"]), int(f["days"])
        taker, turnover = _number(f["taker"]), _number(f["turnover"])
        if (
            not 0 <= days <= min(count, 28)
            or (days > 1 and not f["adjusted"])
            or not 0.55 <= taker <= 1
            or turnover < 20_000
        ):
            raise ValueError("impossible forecast inputs")
        refusal = ""
        if count < 30 or days < 20:
            refusal = "insufficient"
        elif score <= 0:
            refusal = "no_edge"
        if f["accepted"] != str(not refusal):
            raise ValueError("forecast admission differs")
        status = o["status"]
        entry = t + 60
        if (entry >= cutoff) != (status == "boundary"):
            raise ValueError(f"incorrect entry cutoff at {t}")
        if status in FILLED:
            exit_at = int(o["exit_at"])
            buy, sale, ref = (
                _number(o["raw_buy"]),
                _number(o["raw_sell"]),
                _number(f["reference"]),
            )
            if (
                int(o["entry_at"]) != entry
                or not entry < exit_at <= END
                or exit_at % 60
                or min(buy, ref) <= 0
                or abs(buy / ref - 1) > 0.0025 + 1e-12
                or sale < 0
                or (sale == 0) != (status == "writeoff")
                or (exit_at == END and sale != 0)
            ):
                raise ValueError("invalid model execution")
        elif status not in {"boundary", "outside", "inactive"} or any(
            o[k] for k in ("entry_at", "exit_at", "raw_buy", "raw_sell")
        ):
            raise ValueError("invalid cancellation")
        yield _Idea(t, name, turnover, (-score, -taker, name), refusal, o)


@dataclass(slots=True)
class _Position:
    entry: int
    exit: int
    units: float
    cost: float
    proceeds: float
    marks: np.ndarray | None


@dataclass(slots=True)
class _Exposure:
    cost: float
    value_lo: float
    value_hi: float
    stress_lo: float
    stress_hi: float

    def add(self, cost, mark):
        self.cost += cost
        self.value_lo += mark
        self.value_hi += mark
        self.stress_lo += max(cost, mark)
        self.stress_hi += max(cost, mark)

    def caps(self, free: float, risk: float, turnover: float) -> tuple[float, float]:
        # Maximum dollars spent, including entry fees and impact. A stress
        # budget covers the incremental cost plus marked exposure already held.
        fixed = min(free, turnover / 1000, risk / 0.012 - self.cost)

        def bound(value, stress):
            equity = free + value
            return max(
                0.0,
                min(fixed, equity / 5, 0.003 * equity / 0.012, risk / 0.05 - stress),
            )

        return bound(self.value_lo, self.stress_hi), bound(
            self.value_hi, self.stress_lo
        )


def _debit(cap: float, price: float) -> float:
    quantity = floor(max(0.0, cap) / (price * IN) * SCALE) / SCALE
    return quantity * price * IN if quantity * price * 1.0015 >= 10 else 0.0


class _Replay:
    def __init__(self, root: Path, mode: str, marks: Marks | None):
        self.mode = mode
        self.marks = None if marks is None else marks[mode]
        folder = root / mode
        self.trades = _rows(folder / "trades.csv")
        self.trade = next(self.trades, None)
        self.days = _rows(folder / "days.csv")
        with np.load(folder / "clock.npz", allow_pickle=False) as data:
            self.nav, self.cash, self.slots = (
                data[k] for k in ("nav", "cash", "active")
            )
        for v in (self.nav, self.cash, self.slots):
            if v.shape != ((END - START) // 60 + 1,) or not np.isfinite(v).all():
                raise ValueError("incomplete portfolio clock")
        if (
            np.any(self.nav <= 0)
            or np.any(self.cash < -EPS)
            or np.any(self.cash > self.nav + EPS)
        ):
            raise ValueError("invalid capital")
        self.free = 1000.0
        self.risk = 0.0
        self.held: dict[str, _Position] = {}
        self.pending: list[_Idea] = []
        self.reasons = Counter()
        self.entries = self.days_checked = 0
        self.sized = self.bounded = self.bounded_buys = self.ambiguous = 0
        self.max_error = 0.0

    def _day(self, n: int):
        a = n - DAY // 60
        row = next(self.days, None)
        segment = self.nav[a : n + 1]
        delta = segment[-1] - segment[0]
        if (
            row is None
            or int(row["stamp"]) != START + 60 * a
            or int(row["entries"]) != self.entries
            or int(row["open"]) != self.slots[n]
            or row["hit"] != str(bool(segment[-1] >= 1.05 * segment[0]))
        ):
            raise ValueError("daily clock or purchase count mismatch")
        for name, value in {
            "start_nav": segment[0],
            "end_nav": segment[-1],
            "pnl": delta,
            "return_pct": 100 * delta / segment[0],
            "drawdown_pct": 100 * (segment / np.maximum.accumulate(segment) - 1).min(),
        }.items():
            _equal(row[name], value, name)
        self.entries = 0
        self.days_checked += 1

    def _open(self, n: int, t: int) -> _Exposure:
        # Check the prior close before any sales, including at midnight.
        if self.slots[n] != len(self.held) or len(self.held) > 16:
            raise ValueError("holding count mismatch")
        _equal(self.cash[n], self.free, "cash")
        aggregate = max(0.0, float(self.nav[n] - self.cash[n]))
        total = kept = stress = 0.0
        for p in self.held.values():
            if p.marks is not None:
                value = p.units * float(p.marks[(t - p.entry) // 60 - 1])
                total += value
                if p.exit > t:
                    kept += value
                    stress += max(value, p.cost)
        if self.marks is not None or not self.held or t == END:
            _equal(self.nav[n], self.free + total, "liquidation NAV")
            self.max_error = max(
                self.max_error, abs(float(self.nav[n]) - self.free - total)
            )
        if (t - START) % DAY == 0:
            if n:
                self._day(n)
            self.risk = 0.015 * float(self.nav[n])
        sold = False
        for name in tuple(self.held):
            p = self.held[name]
            if p.exit == t:
                self.free += p.proceeds
                self.risk -= max(0.0, p.cost - p.proceeds)
                del self.held[name]
                sold = True
        cost = sum(p.cost for p in self.held.values())
        if self.marks is not None or not self.held:
            return _Exposure(cost, kept, kept, stress, stress)
        # Total retained marks are known unless only part of the book exited.
        # Worst concentration puts the whole marked value in the cheapest lot.
        floor_value = 0.0 if sold else aggregate
        ceiling = cost + max(0.0, aggregate - min(p.cost for p in self.held.values()))
        return _Exposure(cost, floor_value, aggregate, max(cost, floor_value), ceiling)

    def _state(self, idea: _Idea, reason: str):
        actual = idea.result[self.mode]
        if actual != reason:
            raise ValueError(
                f"{self.mode} {idea.stamp} {idea.asset}: expected {reason}, got {actual}"
            )
        self.reasons[reason] += 1

    def _purchase(
        self, idea: _Idea, row: dict, t: int, exposure: _Exposure, lo: float, hi: float
    ):
        out = idea.result
        if (
            int(row["stamp"]) != idea.stamp
            or int(row["entry_at"]) != t
            or int(row["exit_at"]) != int(out["exit_at"])
            or row["exit"] != out["status"]
        ):
            raise ValueError("trade timestamp or outcome mismatch")
        price, sale, qty = (
            _number(out["raw_buy"]),
            _number(out["raw_sell"]),
            _number(row["quantity"]),
        )
        _equal(row["buy_mid"], price, "buy price", tol=1e-18)
        _equal(row["sell_mid"], sale, "sell price", tol=1e-18)
        ticks = qty * SCALE
        if (
            qty <= 0
            or not isfinite(ticks)
            or abs(ticks - round(ticks)) > max(1e-6, 2 * ulp(ticks))
        ):
            raise ValueError("order violates quantity step")
        debit = qty * price * IN
        proceeds = qty * sale * OUT
        _equal(row["cost"], debit, "debit")
        _equal(row["pnl"], proceeds - debit, "profit")
        # A floored quantity costs at most one unit step less than the cap.
        # Compare dollars so tiny token prices do not amplify FP cash drift.
        if (
            qty * price * 1.0015 < 10 - EPS
            or debit > hi + EPS
            or debit < lo - price * IN / SCALE - EPS
        ):
            raise ValueError(
                f"{self.mode} {idea.asset} {t}: debit {debit} outside caps [{lo}, {hi}]"
            )
        exit_at = int(row["exit_at"])
        marks = None
        if self.marks is not None:
            marks = self.marks.get((idea.stamp, idea.asset))
            if (
                not isinstance(marks, np.ndarray)
                or marks.shape != ((exit_at - t) // 60,)
                or not np.isfinite(marks).all()
                or np.any(marks < 0)
                or np.count_nonzero(marks == 0) != int(exit_at == END)
                or (exit_at == END and marks[-1] != 0)
            ):
                raise ValueError("missing or invalid liquidation marks")
        self.held[idea.asset] = _Position(t, exit_at, qty, debit, proceeds, marks)
        self.free -= debit
        if self.free < -EPS:
            raise ValueError("overdrawn cash")
        exposure.add(debit, qty * price * OUT)
        self.entries += 1

    def _fills(self, t: int, exposure: _Exposure):
        trades = {}
        while self.trade is not None and int(self.trade["entry_at"]) == t:
            name = self.trade["asset"]
            if name in trades or len(trades) >= 16:
                raise ValueError("duplicate or excess purchases")
            trades[name] = self.trade
            self.trade = next(self.trades, None)
        if self.trade is not None and int(self.trade["entry_at"]) < t:
            raise ValueError("trades out of order")
        for idea in self.pending:
            status = idea.result["status"]
            if status not in FILLED:
                self._state(idea, status)
                continue
            if idea.asset in self.held:
                raise ValueError("overlapping positions")
            price = _number(idea.result["raw_buy"])
            lo, hi = (
                (0.0, 0.0)
                if len(self.held) >= 16
                else exposure.caps(self.free, self.risk, idea.turnover)
            )
            lower, upper = _debit(lo, price), _debit(hi, price)
            self.sized += 1
            bounded = upper - lower > EPS
            if bounded:
                self.bounded += 1
                self.ambiguous += int(lower == 0)
            row = trades.pop(idea.asset, None)
            if row is None:
                if _debit(lo - EPS, price) > 0:
                    raise ValueError(
                        f"missing eligible purchase {self.mode} {idea.asset} {t}"
                    )
                self._state(idea, "budget")
            else:
                if _debit(hi + EPS, price) == 0:
                    raise ValueError("purchase exceeds available budget")
                self._purchase(idea, row, t, exposure, lo, hi)
                self.bounded_buys += int(bounded)
                self._state(idea, "bought")
        if trades:
            raise ValueError("unexpected purchase")

    def step(self, n: int, t: int, batch: list[_Idea]):
        exposure = self._open(n, t)
        self._fills(t, exposure)
        self.pending = []
        # Queue the current minute's ranked signals only after prior fills.
        for idea in batch:
            if idea.result["status"] == "boundary":
                self._state(idea, "boundary")
            elif self.mode == "primary" and idea.refusal:
                self._state(idea, idea.refusal)
            elif idea.asset in self.held:
                self._state(idea, "held")
            else:
                self.pending.append(idea)

    def finish(self, count: int) -> dict:
        if (
            self.pending
            or self.held
            or self.trade is not None
            or next(self.days, None) is not None
            or self.reasons.total() != count
            or (self.marks is not None and len(self.marks) != self.reasons["bought"])
        ):
            raise ValueError("unmatched positions, marks, ideas or days")
        return {
            "purchases": self.reasons["bought"],
            "reasons": dict(self.reasons),
            "days": self.days_checked,
            "size_checks": self.sized,
            "exact_size_checks": self.sized - self.bounded,
            "bounded_size_checks": self.bounded,
            "bounded_purchases": self.bounded_buys,
            "ambiguous_decisions": self.ambiguous,
            "ending_nav": float(self.nav[-1]),
            "peak_positions": int(self.slots.max()),
            "max_nav_error": self.max_error if self.marks is not None else None,
        }


def verify_selection(
    root: Path, *, strict_boundary: bool = True, marks: Marks | None = None
) -> dict:
    """Check both books, retaining just one decision batch and the current holdings.

    Optional marks[mode][(decision_stamp, symbol)] contains one net liquidation
    price per minute held, from entry inclusive to sale exclusive.
    """
    if marks is not None and set(marks) != set(MODES):
        raise ValueError("need marks for both modes")
    cutoff = END - (31 if strict_boundary else 30) * 60
    books = [_Replay(root, m, marks) for m in MODES]
    batches = groupby(_ideas(root, cutoff), key=lambda idea: idea.stamp)
    current = next(batches, None)
    count = 0
    for n, t in enumerate(range(START, END + 1, 60)):
        batch = []
        if current is not None and current[0] == t:
            batch = sorted(current[1], key=lambda idea: idea.rank)
            count += len(batch)
            current = next(batches, None)
        for book in books:
            book.step(n, t, batch)
    if current is not None:
        raise ValueError("out-of-range batch")
    return {
        "ok": True,
        "strict_boundary": strict_boundary,
        "individual_marks": marks is not None,
        "ideas": count,
        "minutes": (END - START) // 60,
        "modes": {book.mode: book.finish(count) for book in books},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument(
        "--legacy-cutoff",
        action="store_true",
        help="allow entry exactly 31 minutes before END",
    )
    args = parser.parse_args(argv)
    try:
        result = verify_selection(args.result, strict_boundary=not args.legacy_cutoff)
    except (OSError, ValueError, KeyError, csv.Error, EOFError) as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": type(exc).__name__,
                    "detail": str(exc) if isinstance(exc, ValueError) else "",
                }
            )
        )
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
