"""Ex-post weekly upper bounds on the frozen V3 candidate paths. Offline only.

Nothing here is usable at entry time. A bound below the goal rules out reaching
the goal by merely picking a better subset of these paths. The reverse is false.
Frozen entry prices, stops, timing, splits and costs are indispensable assumptions.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pressure_policy import FEE, HORIZON, IMPACT, STEP, UNIT, WEEK
from research_pressure_data import DATA_START, END, START, Market, market_panel
from research_pressure_execution import Costs, Sale
from research_pressure_model import label, proposal
from research_pressure_study import checksums

SELL = (1 - FEE) * (1 - IMPACT)


@dataclass(frozen=True, eq=False)
class CapacityPath:
    entry: int
    debit: float
    fraction: float
    legs: tuple[Sale, ...]
    market: Market

    def when(self, leg: Sale) -> int:
        # The frozen decision occurs one minute before the buy.
        return self.entry + (leg.minute - 1) * 60

    def carried(self, start: int) -> bool:
        return (
            self.entry < start
            and sum(s.part for s in self.legs if self.when(s) < start) < 1
        )

    def mark(self, at: int) -> float:
        # Same previous close as Book.advance, net of hypothetical exit costs.
        return float(self.market.minute[(at - DATA_START) // 60 - 1, 3]) * SELL

    def upside(self, start: int, at: int, closing: bool, loss: bool = False) -> float:
        """Upper gain (or loss magnitude) per dollar since entry/Monday."""
        direction = -1 if loss else 1
        carry = self.entry < start
        anchor = self.mark(start) if carry else self.debit
        # Actual sells at t precede buys at t, but not the week-end valuation.
        cutoff = at - int(closing)
        paid = [s for s in self.legs if start <= self.when(s) <= cutoff]
        final = self.mark(at)
        if paid and paid[0].kind == "tp1":
            first = paid[0].price * (1 - FEE)
            other = paid[1].price * (1 - FEE) if len(paid) > 1 else final
            # units//2 uses at most half. The minimum first leg is worth
            # 5 quote at entry, hence the rounding error is <= price/(20*UNIT).
            rounding = min(0.5, self.debit / (20 * UNIT))
            final = (
                0.5 * (first + other)
                + direction * max(0.0, direction * (other - first)) * rounding
            )
        elif paid:
            # Single full exit, including the remainder of an older position.
            final = paid[0].price * (1 - FEE)
        if not (math.isfinite(final) and math.isfinite(anchor) and anchor > 0):
            raise ValueError("invalid mark or execution")
        return max(0.0, direction * (final / anchor - 1))


def ceiling(paths: list[CapacityPath], start: int, end: int) -> float:
    return limits(paths, start, end, {})[0]


def limits(
    paths: list[CapacityPath],
    start: int,
    end: int,
    inherited: dict[CapacityPath, float],
) -> tuple[float, dict[CapacityPath, float]]:
    """Return a fraction of capital at Monday's mark. Includes carry-in risk.

    Relax cash, daily risk, repeat-asset, slot, turnover and minimum-order
    constraints. Allow past losers to disappear. Retain the two-buy wave cap,
    per-trade stop budget and position-size fraction. Each opening position is
    weighted by its marked share of initial NAV, hence at most the best positive
    carry return can be added. Overlapping bound terms need not be attainable.
    """
    older = [p for p in paths if p.carried(start)]
    waves: dict[int, list[CapacityPath]] = defaultdict(list)
    for p in paths:
        if start <= p.entry < end:
            waves[p.entry].append(p)
    prior: list[tuple[float, list[CapacityPath]]] = []

    def change(t: int, loss: bool = False) -> float:
        closing = t == end
        gains = [p.upside(start, t, closing, loss) for p in older]
        # The portfolio is long-only. Carried weights sum to <= 1 and
        # individually cannot exceed their previous-week caps.
        v = min(
            max(gains, default=0.0),
            sum(x * inherited.get(p, 1.0) for p, x in zip(older, gains, strict=True)),
        )
        for bound, group in prior:
            contributions = sorted(
                (p.fraction * p.upside(start, t, closing, loss) for p in group),
                reverse=True,
            )
            v += bound * sum(contributions[:2])
        return v

    for t, group in sorted(waves.items()):
        # An earlier buy in the very same wave can increase the next order's
        # sizing NAV at the previous close. Upper-bound both orders by that NAV.
        cap = 1 + change(t)
        if len(group) > 1:
            cap *= 1 + max(p.fraction * p.upside(start, t, False) for p in group)
        prior.append((cap, group))
    # The same relaxed position maxima also upper-bound losses. A positive
    # minimum closing NAV lets us safely cap each new carry-in weight. We
    # deliberately allow all initial units to remain after a partial sale.
    # If that lower bound vanishes, keep the looser fully invested limit.
    floor = 1 - change(end, True)
    caps = {}
    if floor > 1e-8:
        for bound, group in prior:
            for p in group:
                if p.carried(end):
                    caps[p] = min(
                        1.0, bound * p.fraction * p.mark(end) / p.debit / floor
                    )
    return change(end), caps


def capacity(
    rows: pd.DataFrame, markets: dict[str, Market], start: int, end: int
) -> list[dict]:
    if (
        end <= start
        or (end - start) % WEEK
        or rows.duplicated(["stamp", "asset"]).any()
        or not rows.stamp.between(start, end - 1).all()
        or (rows.stamp % STEP != 0).any()
        or not rows.asset.isin(markets).all()
        or not rows.eligible.all()
    ):
        raise ValueError("invalid eligible set")
    paths = []
    states = rows["fill_state"].tolist() if "fill_state" in rows else [None] * len(rows)
    for r, expected in zip(rows.itertuples(), states, strict=True):
        item = proposal(r)
        if item.decision_at >= end - HORIZON:
            continue
        market = markets[item.pair.split("/")[0]]
        result = label(item, market, Costs(), end)
        if expected is not None and result.reason != expected:
            raise ValueError("changed execution paths")
        if result.reason not in ("filled", "open"):
            continue
        debit = result.price * (1 + FEE)
        loss = debit - item.idea().stop * SELL
        if not 0 < loss < debit:
            raise ValueError("invalid risk")
        fraction = min(0.2, 0.003 * debit / loss)
        paths.append(
            CapacityPath(item.decision_at + 60, debit, fraction, result.sales, market)
        )
    out = []
    inherited: dict[CapacityPath, float] = {}
    for a in range(start, end, WEEK):
        b = a + WEEK
        current = [p for p in paths if a <= p.entry < b or p.carried(a)]
        relaxed = 100 * ceiling(current, a, b)
        gain, inherited = limits(current, a, b, inherited)
        upper = 100 * gain
        if upper > relaxed + 1e-8:
            raise ArithmeticError("carry restriction increased ceiling")
        out.append(
            {
                "week": a,
                "entries": sum(p.entry >= a for p in current),
                "carried": sum(p.entry < a for p in current),
                "whole_carry_pct": relaxed,
                "upper_pct": upper,
                "ruled_out": upper < 5 - 1e-8,
            }
        )
    return out


def common_move(used: np.ndarray, slots: np.ndarray, *, minutes: int) -> dict:
    """Instantaneous 5% common close-price decline on the marked risky share."""
    if (
        used.shape != slots.shape
        or used.shape != (minutes + 1,)
        or minutes <= 0
        or not np.isfinite(used).all()
        or not np.isfinite(slots).all()
        or np.min(used) < -1e-8
        or np.max(used) > 1 + 1e-8
        or np.min(slots) < 0
        or np.max(slots) > 16
        or np.any(slots != np.floor(slots))
    ):
        raise ValueError("invalid portfolio timeline")
    loss_pct = 5 * used[1:]
    return {
        "minutes": minutes,
        "multi_minutes": int((slots[1:] >= 2).sum()),
        "over_1_5_minutes": int((loss_pct > 1.5 + 1e-10).sum()),
        "peak_shock_pct": float(np.max(loss_pct)),
    }


def analyse(data: Path, result: Path) -> dict:
    if checksums(result) != json.loads(
        (result / "hashes.json").read_text(encoding="utf-8")
    ):
        raise ValueError("simulation outputs changed")
    markets = market_panel(data)

    # Use Python's round-trip conversion for the price-sensitive fields.
    def number(raw: str) -> float:
        return float(raw) if raw else math.nan

    converters: dict[Hashable, Callable[[str], float]] = {
        k: number for k in ("reference", "pressure", "distance", "turnover")
    }
    signals = pd.read_csv(result / "forecasts.csv.gz", converters=converters)
    if (
        len(signals) != len(markets) * ((END - START) // STEP)
        or not signals.valid[signals.eligible].all()
        or signals.eligible.isna().any()
        or not signals.asset.isin(markets).all()
        or (signals.stamp % STEP != 0).any()
        or not signals.stamp.between(START, END - 1).all()
    ):
        raise ValueError("incomplete market grid")
    labels = pd.read_csv(result / "outcomes.csv.gz")[["asset", "stamp", "fill_state"]]
    paths = signals.merge(
        labels, on=["stamp", "asset"], how="left", validate="one_to_one"
    )
    table = capacity(pd.DataFrame(paths[paths.eligible]), markets, START, END)
    shock = {}
    # Only runs sharing these eligible paths and default execution costs belong here.
    for name in ("primary", "raw", "raw_reverse", "raw_fomc"):
        weeks = pd.read_csv(result / name / "weeks.csv")
        for row, actual in zip(table, weeks.to_dict("records"), strict=True):
            if (
                row["week"] != actual["week"]
                or not np.isfinite(float(actual["return_pct"]))
                or float(actual["return_pct"]) > row["upper_pct"] + 1e-8
            ):
                raise ArithmeticError("portfolio exceeded its upper bound")
            row[name + "_pct"] = float(actual["return_pct"])
        with np.load(result / name / "clock.npz", allow_pickle=False) as timeline:
            shock[name] = common_move(
                timeline["used"], timeline["slots"], minutes=(END - START) // 60
            )
    return {
        "weeks": table,
        "entries": sum(r["entries"] for r in table),
        "whole_carry_below_5": sum(r["whole_carry_pct"] < 5 - 1e-8 for r in table),
        "below_5": sum(r["ruled_out"] for r in table),
        "upper_median_pct": float(np.median([r["upper_pct"] for r in table])),
        "upper_max_pct": max(r["upper_pct"] for r in table),
        "common_decline": shock,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyse(args.data, args.result), indent=2, allow_nan=False))
