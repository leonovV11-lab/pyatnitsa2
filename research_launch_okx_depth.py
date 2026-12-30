"""Ex post *upper bound*, never a trading or scoring function.

With hindsight we retain only profitable pieces, relax lot and minimum
constraints, and solve each name's fractional sale problem in descending
price order. Volumes, price cap, schedule and the common budget remain.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_day_trade import BASE, Costs
from research_launch_holdout_data import _file
from research_launch_okx_book import AMOUNT
from research_launch_okx_earlier import calendar, load
from research_launch_okx_fills import HORIZON, SELL_FROM, Grid, dec, floor_step, live
from research_launch_okx_model import HOUR, LENGTH, features
from research_launch_okx_paths import load_history
from research_launch_okx_source import START, STOP, WARM
from research_launch_okx_verify import checked

FREE = replace(BASE, fee=0.0, impact=0.0)
SAME_CLOCK = ("analog", "liquid", "forced", "carry")
CASES = ("net", "market", "free", "market_free")


@dataclass(frozen=True)
class Curve:
    # Slopes are net profit per USDT spent. Segments from the best sale first.
    pieces: tuple[tuple[float, float], ...] = ()

    def profit(self, balance: float):
        if not math.isfinite(balance) or balance < 0:
            raise ValueError("negative cash or non-finite balance")
        available = 0.1 * balance
        result = 0.0
        for size, slope in self.pieces:
            spend = min(available, size)
            result += spend * slope
            available -= spend
            if available <= 0:
                break
        return result


def opportunity(g: Grid, ref: float, hour: float, path: np.ndarray, c: Costs):
    """Maximum contribution of one name, ignoring minimums & quantity grids."""
    if (
        path.shape != (HORIZON, 7)
        or not math.isfinite(hour + ref)
        or hour < 0
        or ref <= 0
    ):
        raise ValueError("bad 6h tape or history")
    guard, buy = path[c.lag - 1], path[c.lag]
    if (
        hour == 0
        or not live(guard)
        or not live(buy)
        or abs(float(guard[3]) / ref - 1) > 0.005 + 1e-14
    ):
        return Curve()
    entry = max(dec(buy[0]), dec(buy[5]) / dec(buy[4])) * (1 + dec(c.impact))
    price = g.tick * (entry / g.tick).to_integral_value(rounding=ROUND_CEILING)
    if price > dec(ref) * D("1.005"):
        return Curve()
    share = dec(c.participation)
    budget = min(dec(hour * 0.001), dec(buy[4]) * share * price)
    # To have ONE base unit left after buying, spend price/(1-fee).
    keep = 1 - dec(c.fee)
    cost = price / keep
    offers = []
    for z in path[SELL_FROM:]:
        if not live(z):
            continue
        p = g.tick * floor_step(dec(z[5]) / dec(z[4]) * (1 - dec(c.impact)), g.tick)
        if p * keep > cost:
            offers.append((p * keep / cost - 1, dec(z[4]) * share * cost))
    parts = []
    for gain, limit in sorted(offers, reverse=True):
        booked = min(limit, budget)
        if booked <= 0:
            break
        parts.append((float(booked), float(gain)))
        budget -= booked
    return Curve(tuple(parts))


def scope(hour: np.ndarray):
    if hour.ndim != 3 or hour.shape[0] != HOUR or hour.shape[2] != 7:
        raise ValueError("past hour required")
    price = hour[-1, :, 3]
    paid = hour[:, :, 5].sum(0)
    valid = np.isfinite(hour).all((0, 2)) & (price > 0) & (paid >= 0)
    return price, paid, valid


def layer(grids, past: np.ndarray, path: np.ndarray, c: Costs, ids: np.ndarray | None):
    price, hour, ok = scope(past)
    if path.shape != (HORIZON, len(grids), 7) or len(grids) != len(price):
        raise ValueError("cross-section shape")
    if ids is not None:
        keep = np.zeros(len(price), bool)
        keep[ids] = True
        if (keep & ~ok).any():
            raise ValueError("missing historical inputs for allowed symbol")
        ok = keep
    return tuple(
        opportunity(g, price[i], hour[i], path[:, i], c) if ok[i] else Curve()
        for i, g in enumerate(grids)
    )


def best(names, curves, cash: float):
    gains = [(name, w.profit(cash)) for name, w in zip(names, curves, strict=True)]
    pos = sorted((v for v in gains if v[1] > 0.0), key=lambda z: -z[1])[:9]
    return math.fsum(v[1] for v in pos), tuple(v[0] for v in pos)


def simulate(names, layers, cash: float):
    if not math.isfinite(cash) or cash <= 0 or len(layers) != 4:
        raise ValueError("need four consecutive decisions and positive cash")
    start = cash
    events = []
    for spans in layers:
        profit, coins = best(names, spans, cash)
        events.append((cash, profit, coins))
        cash += profit
    return cash / start - 1, events


def tracks(grids, names, t, raw, relative):
    past = raw[relative - HOUR : relative]
    path = raw[relative : relative + HORIZON]
    prior = raw[relative - HOUR * LENGTH : relative].reshape(
        LENGTH, HOUR, len(names), 7
    )
    v = features(t, names, prior)
    valid = np.zeros(len(names), bool)
    valid[v.ids] = True
    if (valid & ~scope(past)[2]).any():
        raise ValueError("candidate with missing turnover")
    out = {}
    for key, wide, costs in [("net", "market", BASE), ("free", "market_free", FREE)]:
        out[wide] = layer(grids, past, path, costs, None)
        out[key] = tuple(
            a if ok else Curve() for a, ok in zip(out[wide], valid, strict=True)
        )
    return v.ids, out


def measure(names, grids, raw, warm, start, stop, nav, bounds, forecasts):
    if not (
        start - warm >= LENGTH * HOUR
        and (stop - start) % DAY == 0
        and len(raw) == stop - warm
        and len(bounds) == (stop - start) // HORIZON
        and all(len(nav[k]) == stop - start + 1 for k in SAME_CLOCK)
    ):
        raise ValueError("inconsistent calendar")
    daily = []
    blocks = []
    for day in range(start, stop, DAY):
        profiles = {k: [] for k in CASES}
        simple = {k: 1.0 for k in CASES}
        for t in range(day, day + DAY, HORIZON):
            row = bounds[(t - start) // HORIZON]
            ids, surfaces = tracks(grids, names, t, raw, t - warm)
            if (
                not np.array_equal(ids, forecasts["asset"][forecasts["tick"] == t])
                or int(row["tick"]) != t
                or len(ids) != int(row["eligible"])
            ):
                raise ValueError("changed eligible universe")
            for k in CASES:
                profiles[k].append(surfaces[k])
                simple[k] *= 1 + float(row[k])
            for book in SAME_CLOCK:
                b = nav[book]
                j = t - start
                cash = float(b[j])
                gain, _ = best(names, surfaces["net"], cash)
                if b[j + HORIZON] > cash + gain + 1e-7:
                    raise ArithmeticError("realised policy breaks ceiling")
        for ref, opening in [
            ("analog", float(nav["analog"][day - start])),
            ("fixed", AMOUNT),
        ]:
            event = {"date": stamp(day)[:10], "basis": ref, "opening": opening}
            for key in CASES:
                f, events = simulate(names, profiles[key], opening)
                event[key] = f
                if not 0 <= f <= simple[key] - 1 + 1e-9:
                    raise ArithmeticError("constrained bound above loose ceiling")
                for j, (cash, profit, symbols) in enumerate(events):
                    blocks.append(
                        {
                            "tick": day + j * HORIZON,
                            "msk": stamp(day + j * HORIZON),
                            "basis": ref,
                            "scenario": key,
                            "start": cash,
                            "profit": profit,
                            "symbols": "|".join(symbols),
                        }
                    )
            if not (
                event["net"] <= event["market"] + 1e-10
                and event["free"] <= event["market_free"] + 1e-10
                and event["net"] <= event["free"] + 1e-10
                and event["market"] <= event["market_free"] + 1e-10
            ):
                raise ArithmeticError("reversed nesting of relaxed opportunities")
            daily.append(event)
    return daily, blocks


def scan(
    root: Path,
    receipt: Path,
    results: Path,
    out: Path,
    series: str = "O",
    history: Path | None = None,
):
    if series == "O":
        warm, start, stop = WARM, START, STOP
        args = load_history(root, receipt)
    elif history is not None and series in ("A", "B"):
        warm, start, stop = calendar(series)
        args = load(series, history, root, receipt)
    else:
        raise ValueError("series needs history")
    names, grids, raw, records = args
    meta = _file(_root(results, "summary.json"))
    doc = json.loads(_read(meta, 200_000), object_pairs_hook=_object)
    if (
        doc["first"] != stamp(start)
        or doc["stop"] != stamp(stop)
        or doc["venue"] != "OKX spot"
    ):
        raise ValueError("different results")
    for f in ("equity.npz", "bounds.csv", "forecasts.npz", "sources.json"):
        if file_hash(_root(results, f)) != doc["sha256"][f]:
            raise ValueError("changed input " + f)
    if records != json.loads(
        _read(_file(_root(results, "sources.json")), 6_000_000),
        object_pairs_hook=_object,
    ):
        raise ValueError("different historical candles")
    with _file(results / "bounds.csv").open(encoding="utf8", newline="") as f:
        bounds = list(csv.DictReader(f))
    nav = checked(results / "equity.npz")
    forecasts = checked(results / "forecasts.npz")
    if tuple(forecasts["names"]) != names:
        raise ValueError("asset index drift")
    daily, blocks = measure(
        names, grids, raw, warm, start, stop, nav, bounds, forecasts
    )
    target = _root(out.parent, out.name)
    if target.exists() and any(target.iterdir()):
        raise ValueError("new folder required")
    target.mkdir(parents=True, exist_ok=True)
    write_rows(target / "blocks.csv", blocks)
    write_rows(target / "daily.csv", daily)
    report = {}
    for basis in ("analog", "fixed"):
        report[basis] = {}
        for key in CASES:
            y = [v[key] for v in daily if v["basis"] == basis]
            report[basis][key] = {
                "days": len(y),
                "below": sum(f < 0.05 for f in y),
                "minimum": min(y),
                "median": float(np.median(y)),
                "maximum": max(y),
            }
    _save(
        target / "summary.json",
        {
            "source": file_hash(meta),
            "series": series,
            "bounds": report,
            "sha256": {f: file_hash(target / f) for f in ("daily.csv", "blocks.csv")},
        },
    )
    print(series, "evaluated", len(blocks), "checked", len(bounds) * len(SAME_CLOCK))
    print(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "receipt", "results", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--series", choices=["A", "B", "O"], default="O")
    p.add_argument("--history", type=Path)
    a = p.parse_args()
    scan(**vars(a))


if __name__ == "__main__":
    main()
