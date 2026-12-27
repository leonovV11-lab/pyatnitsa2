"""Retrospective upper envelope under a FIXED historical admission rule.

This uses the future on purpose, only to bound what an oracle could earn
by selecting a subset. It cannot be used to rank candidates for forecasts.

For a marked portfolio V, cash is nonnegative. Open positions at the week
boundary have weights summing to at most one, so their value together with
the original cash at j is bounded by the best individual multiple from the
boundary to j, or one. A reservation at k buys at most 10% of V[k] per
candidate and at most two candidates. At mark j, replace every loss by zero
and take the two largest positive contributions per k. Applying this to the
previously obtained bounds for V[k] proves each bound by induction. Choices
need not agree across j, and slot, cooldown, liquidity and total allocation
constraints are relaxed. Such a bound can be optimistic, never a forecast.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from research_launch_book import STARTING_CASH
from research_launch_panel import STEP, WEEK, load_week, mark_data, monday, stamp
from research_launch_paths import HOLD, WINDOW, rates
from research_launch_rotation import SIZE as LEADER_WINDOW
from research_launch_study import table


@dataclass(frozen=True)
class Trade:
    asset: str
    signal: int
    opened: int
    exit: int
    buy: float
    sell: float


def multiples(trade, times, quote):
    """Value at the previous close even if an exit occurs at this instant."""
    if not (
        trade.signal < trade.opened < trade.exit
        and trade.buy > 0
        and trade.sell >= 0
        and np.isfinite(trade.buy + trade.sell)
    ):
        raise ValueError("invalid trade or chronology")
    _, _, buy, sell = rates(1)
    value = np.ones(len(times))
    conversion = sell / (buy * trade.buy)
    value[times > trade.exit] = trade.sell * conversion
    for j in np.flatnonzero((times > trade.opened) & (times <= trade.exit)):
        mark = trade.buy
        for t in range(int(times[j]) - 1, trade.opened - 1, -1):
            price = quote(trade.asset, t)
            if np.isfinite(price) and price > 0:
                mark = price
                break
        value[j] = mark * conversion
    return value


def caps(n, items):
    """One portfolio, unit initial wealth, strictly pre-reservation marks."""
    original = np.ones(n)
    possible = np.zeros((n, n))
    grouped = defaultdict(list)
    for k, profile in items:
        if (
            profile.shape != (n,)
            or not np.isfinite(profile).all()
            or (profile < 0).any()
        ):
            raise ValueError("invalid price path")
        if k < 0:
            if profile[0] <= 0:
                raise ValueError("invalid carried position value")
            original = np.maximum(original, profile / profile[0])
        elif k >= n or np.any(profile[: k + 1] != 1):
            raise ValueError("gain before the decision")
        else:
            grouped[k].append(np.maximum(profile - 1, 0.0))
    for k, group in grouped.items():
        possible[k] = 0.1 * np.sort(np.stack(group), axis=0)[-2:].sum(axis=0)
    result = original.copy()
    for j in range(1, n):
        result[j] += np.dot(result[:j], possible[:j, j])
    return result


def _count(value, *path):
    for field in path:
        value = value.get(field) if isinstance(value, dict) else None
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid count or boundary: {'.'.join(path)}")
    return value


def _records(stream, required):
    reader = csv.DictReader(stream)
    header = reader.fieldnames or ()
    if len(set(header)) != len(header) or not required.issubset(header):
        raise ValueError("missing or duplicate report columns")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("malformed report row")
        yield row


def _weeks(dst, case, summary):
    first, stop = _count(summary, "first"), _count(summary, "stop")
    if (
        case not in ("full", "all", "leader")
        or not first < stop <= (103 if case == "all" else 100)
        or _count(summary, "accounts", case, "weeks") != stop - first
        or summary.get("from_msk", monday(first)) != monday(first)
        or summary.get("until_msk", monday(stop)) != monday(stop)
    ):
        raise ValueError("inconsistent study interval")
    with (dst / "weeks.csv").open(encoding="utf8", newline="") as f:
        records = _records(f, {"policy", "week", "begin", "end", "return"})
        weeks = [d for d in records if d["policy"] == case]
    if [row["week"] for row in weeks] != [monday(w) for w in range(first, stop)]:
        raise ValueError("missing, repeated or unordered weeks")
    previous = STARTING_CASH
    for row in weeks:
        opening, closing, change = (float(row[k]) for k in ("begin", "end", "return"))
        if (
            opening != previous
            or not isfinite(closing)
            or closing <= 0
            or not isfinite(change)
            or abs(closing / opening - 1 - change) > 1e-12
        ):
            raise ValueError("inconsistent weekly account")
        previous = closing
    return weeks


def _attempt(record, data, index, symbol, signal, leader):
    entry, exit_offset = int(record["entry"]), int(record["exit"])
    buy, sell = float(record["in_price"]), float(record["out_price"])
    # V7 uses the same entry but its own 72h exit. V6/V8 export 12 digits.
    price = float(data["in_price"][index])
    if entry != data["entry"][index] or buy != (
        price if leader else float(f"{price:.12g}")
    ):
        raise ValueError("entry differs from the panel")
    if entry == -1:
        if exit_offset != -1 or buy != 0 or sell != 0:
            raise ValueError("invalid rejected attempt")
        return None
    hold = 3 * HOLD if leader else HOLD
    # Six liquidation attempts start at event + 3. A full loss is recorded
    # only after the last of those six openings has also failed.
    earliest, latest = (9, hold + 8) if sell == 0 else (3, hold + 7)
    if entry != 1 or not earliest <= exit_offset <= latest:
        raise ValueError("invalid fill or exit delay")
    if not leader and (
        exit_offset != data["exit"][index]
        or sell != float(f"{data['out_price'][index]:.12g}")
    ):
        raise ValueError("exit differs from the panel")
    return Trade(symbol, signal, signal + entry, signal + exit_offset, buy, sell)


def admitted(panel, dst, case, summary):
    """Stream one panel week at a time and reconcile the complete input before writing."""
    leader = case == "leader"
    label, asset = ("time", "symbol") if leader else ("time_msk", "asset")
    required = {label, asset, "entry", "exit", "in_price", "out_price"}
    required.update(("policy", "tick", "asset") if leader else ("scored", "approved"))
    stop = summary["stop"]
    horizon = LEADER_WINDOW if leader else WINDOW
    total = scored = accepted = 0
    with (
        (dst / "decisions.csv").open(encoding="utf8", newline="")
        if leader
        else gzip.open(dst / "forecasts.csv.gz", "rt", encoding="utf8", newline="")
    ) as f:
        records = (
            d for d in _records(f, required) if not leader or d["policy"] == case
        )
        current = next(records, None)
        for w in range(summary["first"], stop):
            data = load_week(panel, w)
            names = data["names"]
            clock = {stamp(w, t): t for t in range(0, WEEK, STEP)}
            ids = np.flatnonzero(data["eligible"])
            eligible = {
                (int(data["tick"][i]), str(names[data["asset"][i]])): int(i)
                for i in ids
            }
            if len(eligible) != len(ids):
                raise ValueError("duplicate eligible pair at one decision")
            rows = []
            count, last = 0, -1
            while current is not None and current[label] in clock:
                d, current = current, next(records, None)
                tick, symbol = clock[d[label]], d[asset]
                i = eligible.pop((tick, symbol), None)
                if i is None:
                    raise ValueError("foreign or repeated decision")
                order = tick if leader else i
                if order <= last:
                    raise ValueError("unordered or repeated decision")
                last = order
                total += 1
                signal = w * WEEK + tick
                valid = signal + horizon < stop * WEEK
                if leader:
                    if (
                        not valid
                        or int(d["tick"]) != tick
                        or int(d["asset"]) != data["asset"][i]
                    ):
                        raise ValueError("unexpected leader identity or horizon")
                else:
                    if d["approved"] not in ("0", "1") or d["scored"] != str(
                        int(valid)
                    ):
                        raise ValueError("inconsistent forecast flag or horizon")
                    scored += int(valid)
                    if not valid and any(
                        d[key] for key in ("entry", "exit", "in_price", "out_price")
                    ):
                        raise ValueError("unexpected outcome beyond study horizon")
                    if not valid or d["approved"] != "1":
                        continue
                count += 1
                attempt = _attempt(d, data, i, symbol, signal, leader)
                if attempt is not None:
                    rows.append(attempt)
            if not leader and eligible:
                raise ValueError("incomplete weekly forecast panel")
            accepted += count
            yield w, names, count, rows
        if current is not None:
            raise ValueError("decision outside the ordered weekly calendar")
    if leader:
        expected = _count(summary, "warnings", "leader", "candidates")
    else:
        if total != _count(summary, "coverage", "forecasts") or scored != _count(
            summary, "coverage", "scored"
        ):
            raise ValueError("forecast coverage differs from summary")
        expected = _count(summary, "coverage", "approved")
    if accepted != expected:
        raise ValueError("incomplete admitted set")


def prices(panel, w, known):
    marks = mark_data(panel, w)
    ids = marks["ids"]
    if np.any(ids < 0) or np.any(ids >= len(known)) or len(set(ids)) != len(ids):
        raise ValueError("unknown or repeated mark identifier")
    return {str(known[idx]): marks["marks"][:, j] for j, idx in enumerate(ids)}


def run(panel: Path, dst: Path, case):
    summary = json.loads((dst / "summary.json").read_bytes())
    weeks = _weeks(dst, case, summary)
    output = []
    previous = {}
    previous_rows = []
    for record, (w, names, count, rows) in zip(
        weeks, admitted(panel, dst, case, summary), strict=True
    ):
        now = prices(panel, w, names)

        def quote(asset, t, past=previous, current=now, week=w):
            date = t // WEEK
            if date not in (week - 1, week):
                raise ValueError("unexpected horizon")
            quotes = (current if date == week else past).get(asset)
            return np.nan if quotes is None else quotes[t % WEEK]

        begin = w * WEEK
        dates = begin + np.arange(0, WEEK + 1, STEP)
        carried = [r for r in previous_rows if r.exit >= begin]
        attempts = carried + rows
        profile = [
            ((r.signal - begin) // STEP, multiples(r, dates, quote)) for r in attempts
        ]
        upper = float(caps(len(dates), profile)[-1] - 1.0)
        if not isfinite(upper):
            raise ValueError("nonfinite bound")
        # Input prices in forecasts.csv.gz retain twelve significant digits.
        # Allow 1e-7 of NAV in comparisons, including in the target test.
        actual = float(record["return"])
        if actual > upper + 1e-7:
            raise AssertionError((w, case, actual, upper))
        output.append(
            {
                "week": monday(w),
                "admitted": count,
                "fillable": len(rows),
                "carry_options": len(carried),
                "upper": upper,
                "actual": actual,
                "below_5pct": upper + 1e-7 < 0.05,
            }
        )
        previous, previous_rows = now, rows
    table(dst / "admission_bound.csv", output)
    return {
        "weeks": len(weeks),
        "below_5pct": sum(int(d["below_5pct"]) for d in output),
        "peak_upper": max(d["upper"] for d in output),
        "no_fill_possible": sum(
            not (d["fillable"] or d["carry_options"]) for d in output
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("policy", choices=("all", "full", "leader"))
    a = parser.parse_args()
    print(json.dumps(run(a.panel, a.result, a.policy)))
