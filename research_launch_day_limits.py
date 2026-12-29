"""Independent diagnostic for fixed daily budgets and perfect-hindsight caps.

No fitted values, portfolio records or signal choices are modified.
python research_launch_day_limits.py INPUT RESULTS OUTPUT --series I
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from research_launch_day_book import stamp
from research_launch_day_input import _root, _save, inventory, post, pre, stream
from research_launch_day_model import SLOTS, order
from research_launch_day_report import _trusted_files, forecasts
from research_launch_day_source import DAY, SERIES, origin
from research_launch_day_study import write_rows
from research_launch_day_trade import BASE, SCALE, Route, lots, settle

START = 1000.0


def dual(cost: np.ndarray, gain: np.ndarray, budget: float, slots: int) -> float:
    """Bound a multiple-choice knapsack by pricing the shared cash constraint.

    For any lambda >= 0 a feasible basket earns no more than lambda * budget
    plus the largest 'slots' nonnegative maxima of gain - lambda * cost.
    Each row is the full set of breakpoints for that asset. Zero is implicit.
    Minimizing over finitely many lambdas keeps the upper-bound property.
    """
    if (
        cost.ndim != 2
        or gain.shape != cost.shape
        or not cost.shape[1]
        or not math.isfinite(budget)
        or budget < 0
        or slots <= 0
        or not np.isfinite(cost + gain).all()
        or (cost < 0).any()
        or np.any(np.diff(cost, axis=1) < 0)
        or ((cost == 0) & (gain > 0)).any()
    ):
        raise ValueError("invalid piecewise cash flow")
    active = (gain > 0).any(1)
    if not active.any() or budget == 0:
        return 0.0
    x, y = cost[active], gain[active]
    j = np.arange(len(x))

    def value(price):
        rewards = y - price * x
        column = rewards.argmax(1)
        best = rewards[j, column]
        selected = np.argsort(-best, kind="stable")[:slots]
        chosen = selected[best[selected] > 0]
        used = x[chosen, column[chosen]].sum()
        return float(price * budget + best[chosen].sum()), float(used)

    limit, used = value(0.0)
    if used > budget:
        low = 0.0
        high = float(np.max(np.divide(y, x, out=np.zeros_like(y), where=x > 0)))
        for _ in range(32):
            mid = (low + high) / 2
            v, demand = value(mid)
            limit = min(limit, v)
            if demand > budget:
                low = mid
            else:
                high = mid
    # Cover floating roundoff in the bound; the realized ledger stays untouched.
    return limit + max(1e-9, abs(limit) * 1e-12)


def envelope(
    z: Route, turnover, capital: float, *, free=False, flexible=False
) -> float:
    if (
        capital <= 0
        or not math.isfinite(capital)
        or len(turnover) != len(z.reference)
        or not np.all(np.isfinite(turnover) & (turnover >= 0))
        or z.costs != BASE
    ):
        raise ValueError("invalid daily reference book")
    price = z.quoted * (1.0 if free else z.costs.buy)
    sell = 1.0 if free else z.costs.sell
    available = np.minimum(
        np.minimum(capital * 0.1, turnover * 0.001), price * z.capacity
    )
    ready = (z.status == "ready") & (available > 0)
    if not ready.any():
        return 0.0
    unit = price[ready, None]
    if flexible:
        costs = available[ready, None]
        gain = costs * (z.high[ready, None] * sell / unit - 1)
    else:
        cap = available[ready, None] / unit
        # Selling after the final execution cap contributes -1 per dollar.
        # It can never improve the supremum when smaller purchases are allowed.
        # The sale schedule is compulsory. Rounding capacity the same way
        # as settle() is essential here: extra capacity at a poor price
        # can displace a later and more profitable sale.
        sale_caps = lots(z.volume[ready]) / SCALE
        sold = np.minimum(np.cumsum(sale_caps, axis=1), cap)
        costs = sold * unit
        widths = np.diff(sold, axis=1, prepend=0.0)
        gain = (widths * (z.prices[ready] * sell - unit)).cumsum(1)
    return dual(costs, gain, 0.9 * capital, 16)


def reset_orders(budget, mask, expected, reserve, capital):
    if (
        not math.isfinite(capital)
        or capital <= 0
        or mask.dtype.kind != "b"
        or mask.shape != budget.shape
        or mask.shape != reserve.shape
        or not np.all(np.isfinite(budget) & (budget > 0))
    ):
        raise ValueError("invalid fixed-day allocation")
    left = 0.90 * capital
    use = []
    for j in order(expected, reserve):
        if mask[j] and BASE.minimum <= budget[j] <= left + 1e-9:
            use.append(int(j))
            left -= budget[j]
            if len(use) == 16:
                break
    return np.asarray(use, dtype=int)


def verify_inputs(p, x, s):
    if (
        not np.array_equal(x["asset"][s], p.ids)
        or not np.array_equal(x["signal_price"][s], p.prices)
        or not np.array_equal(x["turnover"][s], p.turnover)
        or not (x["tick"][s] == p.tick).all()
    ):
        raise ValueError("candidate identity changed")


def limits(key: str, inputs: Path, results: Path):
    spec = SERIES[key]
    folder = _root(results, key)
    doc = _trusted_files(folder, key)
    x = forecasts(folder, key)
    if doc["input_sha256"] != {
        m: o["sha256"] for m, o in inventory(inputs, key)["panels"].items()
    }:
        raise ValueError("source inventory changed")
    with (folder / "blocks.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    start = origin(spec.start)
    out = []
    offset = n = 0
    account = START
    # These are independent hypothetical balances, reset at midnight.
    cash = best = free = wide = START
    signals = bought = won = 0
    for data, i in stream(inputs, key):
        t = int(data["meta"][i, 0])
        if t < start:
            continue
        if (t - start) % DAY == 0:
            cash = best = free = wide = START
            signals = bought = won = 0
        p = pre(data, i)
        z, _ = post(data, i, p, BASE)
        sl = slice(offset, offset + len(p.ids))
        verify_inputs(p, x, sl)
        mh = (x["chosen"][sl] & 1) > 0
        budget = p.offers(cash)
        picked = reset_orders(budget, mh, x["net"][sl], x["reserve"][sl], cash)
        r = settle(z, budget)
        pnl = float(r.pnl[picked].sum())
        signals += len(picked)
        bought += int(r.filled[picked].sum())
        won += int((r.pnl[picked] > 0).sum())
        cash += pnl
        best += envelope(z, p.turnover, best)
        free += envelope(z, p.turnover, free, free=True)
        wide += envelope(z, p.turnover, wide, flexible=True)
        # Independently check the envelope also at the actual block notional.
        observed = float(records[n]["adjusted_pnl"])
        if (
            int(records[n]["tick"]) != t
            or abs(float(records[n]["adjusted_start"]) - account) > 1e-7
            or observed > envelope(z, p.turnover, account) + 1e-7
            or cash > best + 1e-7
            or best > free + 1e-7
            or best > wide + 1e-7
        ):
            raise ArithmeticError("account outside the feasible relaxation")
        account += observed
        n += 1
        offset = sl.stop
        if n % SLOTS == 0:
            out.append(
                {
                    "date": stamp(t)[:10],
                    "currency": spec.quote,
                    "signals": signals,
                    "bought": bought,
                    "won": won,
                    "pnl": cash - START,
                    "fraction": cash / START - 1,
                    "upper": best / START - 1,
                    "free": free / START - 1,
                    "wide": wide / START - 1,
                }
            )
    if len(out) != spec.days or offset != len(x["tick"]) or n != len(records):
        raise ValueError("incomplete fixed-day diagnostic")
    return out


def summary(rows):
    if not rows:
        raise ValueError("empty daily results")
    result = {
        "days": len(rows),
        "signals": sum(r["signals"] for r in rows),
        "bought": sum(r["bought"] for r in rows),
        "won": sum(r["won"] for r in rows),
        "up": sum(r["pnl"] > 0 for r in rows),
        "flat": sum(r["pnl"] == 0 for r in rows),
        "total_pnl": math.fsum(r["pnl"] for r in rows),
        "hit": sum(r["pnl"] >= 50 for r in rows),
        "best": max(r["fraction"] for r in rows),
        "worst": min(r["fraction"] for r in rows),
    }
    for k in ("upper", "free", "wide"):
        result[k] = {
            "below": sum(r[k] + 1e-10 < 0.05 for r in rows),
            "minimum": min(r[k] for r in rows),
            "median": float(np.median([r[k] for r in rows])),
            "worst_date": min(rows, key=lambda a: a[k])["date"],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--series", choices=tuple(SERIES))
    a = parser.parse_args()
    folder = _root(a.destination.parent, a.destination.name)
    folder.mkdir(exist_ok=True, parents=True)
    for k in [a.series] if a.series else SERIES:
        rows = limits(k, a.inputs, a.results)
        report = summary(rows)
        write_rows(folder / (k + ".csv"), rows)
        _save(folder / (k + ".json"), report)
        print(k, report)


if __name__ == "__main__":
    main()
