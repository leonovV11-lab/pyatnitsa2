"""Audit daily results and compare required profit with relaxed ceilings.

python research_launch_day_report.py RESULTS OUT
python research_launch_day_report.py RESULTS OUT --series I
python research_launch_day_report.py RESULTS EXPORT --series I --date 2023-05-01

Historical diagnostics only. No training, network or order endpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import research_launch_data as raw
from research_launch_day_book import OBSERVED, STATUSES, forecast_columns, stamp
from research_launch_day_input import _root, _save
from research_launch_day_model import POLICIES, SLOTS
from research_launch_day_source import DAY, SERIES, STEP, origin
from research_launch_day_study import file_hash, write_rows

TRIALS = 4000
SEED = 181205
FILES = {
    "blocks.csv",
    "days.csv",
    "equity.npz",
    "forecasts.npz",
    "orders.csv",
    "fills.csv",
    "models.json",
}


def comparison(a, b):
    """Paired descriptive resampling of contiguous seven-day circular blocks."""
    if a.ndim != 1 or a.shape != b.shape or len(a) < 14 or not np.isfinite(a - b).all():
        raise ValueError("comparison requires paired full days")
    rng = np.random.default_rng(SEED)
    start = rng.integers(0, len(a), (TRIALS, math.ceil(len(a) / 7)))
    ids = (start[:, :, None] + np.arange(7)).reshape(TRIALS, -1)[:, : len(a)] % len(a)
    diffs = a - b
    low, high = np.quantile(diffs[ids].mean(axis=1), [0.025, 0.975])
    return {"average": float(np.mean(diffs)), "low": float(low), "high": float(high)}


def ceilings(best, wide, turnover):
    if (
        best.shape != wide.shape
        or best.shape != turnover.shape
        or best.ndim != 1
        or not np.all(
            np.isfinite(best + wide + turnover)
            & (best >= 0)
            & (best <= wide + 1e-12)
            & (turnover >= 0)
        )
    ):
        raise ValueError("invalid bound components")
    out = {}
    for a, k, d in ((best, "upper", "max_cash"), (wide, "wide", "max_cash_wide")):
        out[k] = float(0.1 * sum(sorted(a, reverse=True)[:9]))
        out[d] = float(sum(sorted(a * turnover * 0.001, reverse=True)[:16]))
    return out


def feasibility(rows):
    if not rows:
        raise ValueError("empty dates cannot pass")
    cap = loose = zero = 1000.0
    small, nominal, miss, wide, wide_no_size, vol, no_cost = [], [], [], [], [], [], []
    first = date.fromisoformat(rows[0]["date"])
    for i, r in enumerate(rows):
        stamp0 = r["date"]
        profit = 50 * 1.05**i
        if (
            stamp0 != (first + timedelta(days=i)).isoformat()
            or not math.isclose(profit, r["required_profit"])
            or not 0 <= r["upper"] <= r["wide"] + 1.0e-12
            or not 0 <= r["max_cash"] <= r["max_cash_wide"] + 1.0e-7
            or r["max_cash_wide"] > r["max_cash_no_cost"] + 1e-7
        ):
            raise ValueError("nonconsecutive date, invalid bounds or target")
        movement = r["upper"] + 1e-12 < 0.05
        liquidity = r["max_cash"] + 1e-7 < profit
        if movement:
            small.append(stamp0)
        if liquidity:
            vol.append(stamp0)
        if movement or r["max_cash"] + 1e-7 < 50:
            nominal.append(stamp0)
        if movement or liquidity:
            miss.append(stamp0)
        if r["wide"] + 1e-12 < 0.05:
            wide_no_size.append(stamp0)
        if r["wide"] + 1e-12 < 0.05 or r["max_cash_wide"] + 1e-7 < profit:
            wide.append(stamp0)
        if r["max_cash_no_cost"] + 1e-7 < profit:
            no_cost.append(stamp0)
        cap += min(cap * r["upper"], r["max_cash"])
        loose += min(loose * r["wide"], r["max_cash_wide"])
        zero += r["max_cash_no_cost"]
    return {
        "days": len(rows),
        "too_little_movement": len(small),
        "too_little_fixed": len(nominal),
        "too_little_liquidity": len(vol),
        "miss_path": len(miss),
        "miss_even_wide": len(wide),
        "wide_below_five": len(wide_no_size),
        "insufficient_cash_no_cost": len(no_cost),
        "first_infeasible": next(iter(miss), None),
        "first_wide_infeasible": next(iter(wide), None),
        "strict_equity_cap": cap,
        "wide_equity_cap": loose,
        "absolute_no_cost_cap": zero,
        "required_final": 1000 * 1.05 ** len(rows),
    }


def quality(x, mask):
    fill = mask & (x["status"] == 0)
    priced = mask & np.isfinite(x["price_change"])
    y = x["price_change"][priced]
    up = x["p_up"][priced]
    wins = x["pnl"][fill] > 0
    pnl = x["pnl"][mask]
    reserve = x["reserve"][mask]
    net = pnl / reserve

    def mean(a):
        return float(a.mean()) if len(a) else None

    return {
        "n": int(mask.sum()),
        "labels": len(y),
        "filled": int(fill.sum()),
        "won": int(wins.sum()),
        "estimated_fill": mean(x["p_fill"][mask]),
        "fill_rate": mean(fill[mask]),
        "estimated_win": mean(x["p_win"][fill]),
        "observed_win": mean(wins),
        "initial_win": mean(x["initial_win"][fill]),
        "win_brier": mean((x["p_win"][fill] - wins) ** 2),
        "initial_brier": mean((x["initial_win"][fill] - wins) ** 2),
        "fill_brier": mean((x["p_fill"][mask] - fill[mask]) ** 2),
        "dir_brier": mean((up - (y > 0)) ** 2),
        "up": mean(y > 0),
        "correct_sign": mean((up > 0.5) == (y > 0)),
        "covered": mean((x["q10"][priced] <= y) & (y <= x["q90"][priced])),
        "width": mean(x["q90"][priced] - x["q10"][priced]),
        "raw_net": mean(x["initial_net"][mask]),
        "estimated_net": mean(x["net"][mask]),
        "observed_net": mean(net),
        "net_mae": mean(np.abs(x["net"][mask] - net)),
        "raw_mae": mean(np.abs(x["initial_net"][mask] - net)),
        "sum_forecast": float(x["net"][mask] @ reserve),
        "sum_result": float(pnl.sum()),
    }


def _rows(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _trusted_files(folder, key):
    doc = raw._read_json(folder / "summary.json")
    spec = SERIES[key]
    if (
        set(doc["result_sha256"]) != FILES
        or doc["source"]["key"] != key
        or doc["first"] != spec.start
        or doc["stop"] != spec.stop
        or doc["currency"] != spec.quote
        or set(doc["policies"]) != set(POLICIES)
        or doc["primary"] != "adjusted"
    ):
        raise ValueError("wrong series or artifact inventory")
    for name, pin in doc["result_sha256"].items():
        if file_hash(folder / name) != pin:
            raise ValueError("changed result file: " + name)
    return doc


def forecasts(folder, key):
    file = folder / "forecasts.npz"
    keys = {*forecast_columns, *OBSERVED, "names", "policies", "statuses"}
    with ZipFile(file) as z:
        if (
            len(z.filelist) != len(keys)
            or {k + ".npy" for k in keys} != set(z.namelist())
            or sum(m.file_size for m in z.filelist) > 170_000_000
        ):
            raise ValueError("invalid forecast container")
    with np.load(file, allow_pickle=False) as data:
        x = {k: data[k] for k in data.files}
    n = len(x["tick"])
    if (
        not n
        or (np.diff(x["tick"]) < 0).any()
        or (x["tick"] % STEP).any()
        or min(x["tick"]) < origin(SERIES[key].start)
        or max(x["tick"]) >= origin(SERIES[key].stop)
        or set(x["names"])
        != {s for s in x["names"] if s.isalnum() and s.endswith(SERIES[key].quote)}
        or not (0 <= x["asset"].min() <= x["asset"].max() < len(x["names"]))
        or not (0 <= x["status"].min() <= x["status"].max() < len(STATUSES))
        or tuple(x["statuses"]) != STATUSES
        or tuple(x["policies"]) != POLICIES
        or any(x[k].shape != (n,) for k in forecast_columns + OBSERVED)
        or any(
            not np.isfinite(x[k]).all()
            for k in forecast_columns + OBSERVED
            if k != "price_change"
        )
        or any(
            np.any((x[k] < 0) | (x[k] > 1))
            for k in ("p_up", "p_fill", "initial_win", "p_win")
        )
        or np.any(x["reserve"] <= 0)
        or np.any(x["chosen"] > 15)
        or np.any(x["q10"] > x["q50"])
        or np.any(x["q50"] > x["q90"])
    ):
        raise ValueError("bad times, domains or forecasts")
    return x


def describe(rows):
    """Same planned order sizes. Gross shadow returns do not reallocate prior fees."""
    if len(rows) < 14:
        raise ValueError("insufficient daily series")

    def col(k):
        return np.asarray([r[k] for r in rows], float)

    gain = col("gross")
    fee = col("fee") + col("drag")
    if not np.allclose(gain - fee, col("pnl"), atol=1e-7, rtol=1e-11):
        raise ValueError("cost reconciliation")
    return {
        "forecasts": int(col("forecasts").sum()),
        "max_signals": int(col("signals").max()),
        "gross_positive": int((gain > 0).sum()),
        "before_cost_5": int((gain >= 0.05 * col("start")).sum()),
        "lost_to_costs": int(((gain > 0) & (gain <= fee)).sum()),
        "deployed": float(col("spent").sum() / col("start").sum()),
        "daily_extremes": [
            rows[j]["date"]
            for j in (int(col("fraction").argmin()), int(col("fraction").argmax()))
        ],
        "hits": [r["date"] for r in rows if r["hit"] == 1],
    }


def inspect(folder: Path, key: str):
    info = _trusted_files(folder, key)
    spec = SERIES[key]
    days = _rows(folder / "days.csv")
    rows: dict[str, list[dict]] = {
        k: [
            {q: float(v) if q not in ("policy", "date") else v for q, v in r.items()}
            for r in days
            if r["policy"] == k
        ]
        for k in POLICIES
    }
    if len(days) != len(POLICIES) * spec.days:
        raise ValueError("wrong daily series length")
    for k, daily in rows.items():
        value = 1000.0
        if len(daily) != spec.days:
            raise ValueError("missing days")
        for i, r in enumerate(daily):
            if (
                r["date"]
                != (date.fromisoformat(spec.start) + timedelta(days=i)).isoformat()
                or r["start"] != value
                or r["end"] <= 0
                or not math.isclose(
                    r["end"] / r["start"] - 1, r["fraction"], abs_tol=1e-12
                )
                or r["hit"] != (r["end"] >= 1.05 * r["start"])
                or r["fraction"] > r["upper"] + 1e-10
            ):
                raise ValueError("bad daily account")
            value = r["end"]
        if (
            value != info["policies"][k]["final"]
            or sum(r["hit"] for r in daily) != info["policies"][k]["hit"]
        ):
            raise ValueError("wrong final account")
    x = forecasts(folder, key)
    n = len(x["tick"])
    market = _rows(folder / "blocks.csv")
    if len(market) != spec.days * SLOTS:
        raise ValueError("missing decision blocks")
    begin = origin(spec.start)
    reach = []
    offset = 0
    for j, row in enumerate(market):
        tick = begin + j * STEP
        end = offset + int(row["eligible"])
        s = slice(offset, end)
        if (
            int(row["tick"]) != tick
            or end > n
            or not np.all(x["tick"][s] == tick)
            or np.any(np.diff(x["asset"][s]) <= 0)
        ):
            raise ValueError("lost contemporaneous row identity")
        limits = ceilings(x["best_exit"][s], x["best_high"][s], x["turnover"][s])
        for name, want in limits.items():
            if not math.isclose(
                float(row[name]), want, abs_tol=1.0e-9, rel_tol=1.0e-11
            ):
                raise ValueError("impossible outcome limit")
        offset = end
        reach.append(int(row["eligible"]))
    if offset != n or n != info["policies"]["adjusted"]["forecasts"]:
        raise ValueError("incomplete cases")
    a = (x["chosen"] & 1) > 0
    q = {
        "all": quality(x, np.ones(n, bool)),
        "positive": quality(x, x["net"] > 0),
        "selected": quality(x, a),
        "passed_over": quality(x, ~a),
    }
    z = q["selected"]
    money = info["policies"]["adjusted"]
    if (
        z["n"] != money["signals"]
        or z["filled"] != money["bought"]
        or z["won"] != money["won"]
        or not math.isclose(z["sum_result"], money["pnl"], abs_tol=1.0e-7)
    ):
        raise ValueError("orders and selected forecast outcomes disagree")
    returns = {
        k: np.asarray([r["fraction"] for r in daily]) for k, daily in rows.items()
    }
    extra = {k: describe(daily) for k, daily in rows.items()}
    return {
        "series": key,
        "quote": spec.quote,
        "models": len(raw._read_json(folder / "models.json")),
        "symbols": len(np.unique(x["asset"])),
        "inventory": len(x["names"]),
        "blocks": len(reach),
        "eligible": [int(min(reach)), float(np.median(reach)), int(max(reach))],
        "volume": info["source"],
        "quality": q,
        "coverage": feasibility(rows["adjusted"]),
        "stress_coverage": feasibility(rows["stress"]),
        "accounts": info["policies"],
        "days": extra,
        "differences": {
            k: comparison(returns["adjusted"], returns[k])
            for k in ("active", "stress", "raw")
        },
    }


def export(folder: Path, key: str, dest: Path, day: str):
    spec = SERIES[key]
    if not spec.start <= day < spec.stop or date.fromisoformat(day).isoformat() != day:
        raise ValueError("choose a complete day inside the registered series")
    _trusted_files(folder, key)
    x = forecasts(folder, key)
    a = origin(day)

    def generate():
        for i in np.flatnonzero((x["tick"] >= a) & (x["tick"] < a + DAY)):
            selected = int(x["chosen"][i])
            yield {
                "row": int(i),
                "msk": stamp(x["tick"][i]),
                "symbol": x["names"][x["asset"][i]],
                **{
                    k: x[k][i]
                    for k in forecast_columns + OBSERVED
                    if k not in ("asset", "chosen", "status")
                },
                "outcome": STATUSES[int(x["status"][i])],
                **{k: int(bool(selected & (1 << j))) for j, k in enumerate(POLICIES)},
            }

    cols = (
        "row",
        "msk",
        "symbol",
        *(
            k
            for k in forecast_columns + OBSERVED
            if k not in ("asset", "chosen", "status")
        ),
        "outcome",
        *POLICIES,
    )
    write_rows(dest / f"{key}-{day}.csv", generate(), cols)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--series", choices=tuple(SERIES))
    p.add_argument("--date")
    o = p.parse_args()
    folder = _root(o.out.parent, o.out.name)
    folder.mkdir(exist_ok=True, parents=True)
    if o.date:
        if not o.series:
            raise ValueError("date extraction requires a series")
        export(_root(o.results, o.series), o.series, folder, o.date)
        return
    for key in [o.series] if o.series else SERIES:
        info = inspect(_root(o.results, key), key)
        _save(folder / (key + ".json"), info)
        print(
            json.dumps(
                {
                    "key": key,
                    "forecast_count": info["quality"]["all"]["n"],
                    "primary": info["accounts"]["adjusted"],
                },
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
