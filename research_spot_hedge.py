"""Exploratory cash gate vs separately collateralised BTC hedge. No submission interfaces."""
import json
import math
from decimal import ROUND_CEILING
from decimal import Decimal as D
from itertools import pairwise
from pathlib import Path

import numpy as np

from research_spot_portfolio import (
    BUDGET,
    CASES,
    CLOSE,
    DAY,
    FILL_DELAY,
    MORNING,
    Decision,
    Tape,
    midnight,
    simulate,
)
from research_spot_signals import HISTORY, RULES, Screen, decisions
from research_spot_sources import load_spot, supplementary, verify_files
from research_spot_study import PERIODS
from weekly_goal import WEEKLY_PROFIT_TARGET

HOUR = 3600
RESERVE = BUDGET/2
STEP = D(".001")
TICK = D(".10")
MINIMUM = D(50)
STUDIES = {"past": ("2020-01-13", "2022-01-03"), "validation": PERIODS["validation"], "test": PERIODS["test"]}


def history(folder: Path) -> tuple[np.ndarray, dict[int, tuple[float, float | None]]]:
    with np.load(folder/"hedge.npz", allow_pickle=False) as data:
        bars = data["BTCUSDT"]
    if (bars.ndim != 2 or bars.shape[1] != 11 or not np.isfinite(bars).all()
            or np.any(np.diff(bars[:, 0]) != HOUR) or np.any(bars[:, 0] % HOUR)
            or np.any(bars[:, 1:] <= 0)):
        raise ValueError("Incomplete BTC hours")
    for start in (1, 7):
        o, high, low, c = bars[:, start:start+4].T
        if np.any(np.minimum(o, c) < low) or np.any(np.maximum(o, c) > high):
            raise ValueError("Inconsistent BTC OHLC")
    rates = {}
    for ts, rate, mark in json.loads((folder/"payments.json").read_bytes()):
        h, ms = divmod(ts, HOUR*1000)
        if (ms > 15000 or h % 8 or h*HOUR in rates or not math.isfinite(rate) or abs(rate) >= 1
                or (mark is not None and (not math.isfinite(mark) or mark <= 0))):
            raise ValueError("Unverified BTC payment")
        rates[h*HOUR] = (rate, mark)
    if set(rates) != set(map(int, bars[bars[:, 0] % (8*HOUR) == 0, 0])):
        raise ValueError("Missing or extra BTC payment")
    return bars, rates


def weak_days(tape: Tape, first: int, n: int, lag: int) -> list[bool]:
    start = tape.index(first)-lag
    btc = tape.bars[CLOSE, :, tape.symbols.index("BTCUSDT")]
    if start < 84:
        raise ValueError("Missing BTC history")
    return [bool(btc[i-1] < np.mean(btc[i-84:i])) for i in range(start, start+n)]


def gross_spot(tape: Tape, first: int, n: int, ledger: dict) -> np.ndarray:
    """Hold only from the actual opening fill until the spot sale."""
    out = np.zeros(n)
    start = tape.index(first)
    for t in ledger["trades"]:
        lower = (t["entry"]-first)//DAY
        upper = (t["exit"]-first)//DAY+int(t["kind"] in ("mark", "unpriced"))
        j = tape.symbols.index(t["symbol"])
        out[lower:upper] += t["units"] * tape.bars[MORNING, start+lower:start+upper, j]
    return out


def charge(delta: D, raw: D, stress: bool) -> D:
    """Positive delta increases the short, negative delta repurchases it."""
    k = 2 if stress else 1
    if delta > 0:
        fill = raw*(1-D(".001")*k)//TICK*TICK
    else:
        fill = (raw*(1+D(".001")*k)/TICK).to_integral_value(rounding=ROUND_CEILING)*TICK
    return abs(delta) * (abs(fill-raw) + fill*D(".0006")*k)


def target_units(exposure: D, equity: D, quote: D, previous: D) -> D:
    if min(equity, quote) <= 0 or exposure < 0:
        raise ValueError("Bad hedge notional")
    limit = min(exposure, equity/2)
    target = limit/quote//STEP*STEP
    if target*quote < MINIMUM:
        return D(0)
    # A full exit is always allowed. Do not ignore a material excess over the cap.
    if abs(target-previous)*quote < max(MINIMUM, target*quote/4):
        return D(0) if previous*quote > equity/2 else previous
    return target


def cover(first: int, bars: np.ndarray, rates: dict, exposure: np.ndarray, stress: bool) -> dict:
    """Track futures equity once per price change. Spot never augments the margin account."""
    start = int(bars[0, 0])
    offset, rem = divmod(first-start, HOUR)
    n = len(exposure)
    if rem or offset < 0 or offset+n*24 > len(bars):
        raise ValueError("Uncovered hedge interval")
    at = FILL_DELAY + HOUR*(4 if stress else 1)
    daily, orders = [], []
    units = running = fees = funding = previous = D(0)
    guards = proxy = payments = 0
    due = False
    ratio = D(0)
    for i, bar in enumerate(bars[offset:offset+n*24]):
        j, hour = divmod(i, 24)
        t = first+i*HOUR
        raw = D(str(bar[1]))
        running += units*(previous-raw)
        previous = raw
        if units and t in rates:
            rate, mark = rates[t]
            # Hold or charge adverse payment at simultaneous exit. Ordinary orders are off-boundary.
            if not due or rate < 0:
                funding += units * D(str(rate)) * D(str(bar[7] if mark is None else mark))
                payments += 1
                proxy += int(mark is None)
        equity = RESERVE+running+funding-fees
        if units and equity+units*(raw-D(str(bar[7]))) <= D(".10")*units*D(str(bar[7])):
            raise ValueError("Intrahour collateral failure before reduction")
        if due or hour*HOUR == at:
            target = D(0) if due else target_units(D(str(exposure[j])), equity, raw, units)
            if target != units:
                cost = charge(target-units, raw, stress)
                fees += cost
                orders.append({"time": t, "raw": float(raw), "before": float(units),
                               "after": float(target), "cost": float(cost), "guard": due})
                guards += int(due)
                units = target
            due = False
        if units:
            marked = units*D(str(bar[8]))
            conservative = RESERVE+running+funding-fees+units*raw-marked
            if conservative <= marked*D(".10"):
                raise ValueError("Intrahour BTC collateral failure")
            ratio = max(ratio, marked/conservative)
            if conservative < marked*D("1.15"):
                due = True
        if hour == 23:
            last = D(str(bar[4]))
            gross = running+units*(raw-last)
            cost = fees+charge(-units, last, stress)
            nav = RESERVE+gross+funding-cost
            if nav <= 0:
                raise ValueError("Nonpositive separate reserve")
            daily.append({"nav": float(nav), "qty": float(units), "gross": float(gross),
                          "funding": float(funding), "cost": float(cost)})
    return {"orders": orders, "payments": payments, "proxy": proxy, "guards": guards,
            "peak_short_ratio": float(ratio), "daily": daily}


def combined(spot: dict, hedge: dict | None, cash: float = 0.) -> dict:
    values = np.asarray(spot["daily"])
    if values.ndim != 1 or len(values) < 14 or len(values) % 7:
        raise ValueError("Need at least two complete weeks")
    if hedge is not None:
        if len(hedge["daily"]) != len(values):
            raise ValueError("Unaligned hedge history")
        values = values+np.asarray([d["nav"] for d in hedge["daily"]])
    else:
        values = values+cash
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("Invalid daily equity")
    series = np.r_[float(BUDGET), values]
    weekly = series[::7]
    logs = np.diff(np.log(weekly))
    pct = 100*np.expm1(logs)
    return {
        "total": float(100*(series[-1]/series[0]-1)), "drawdown": float(100*(1-series/np.maximum.accumulate(series)).max()),
        "hits": sum(D(str(b)) >= D(str(a))*(1+WEEKLY_PROFIT_TARGET) for a, b in pairwise(weekly)),
        "positive": int((pct > 1e-10).sum()), "weeks": len(pct),
        "geometric": 100*math.expm1(float(logs.mean())), "average": float(pct.mean()), "best": float(pct.max()),
        "worst": float(pct.min()), "without_best": 100*math.expm1(float((logs.sum()-logs.max())/(len(logs)-1))),
        "weekly_nav": weekly.tolist(), "pct": pct.tolist(),
    }


def run_hedge(root: Path) -> dict:
    plan = json.loads((root/"edge-plan.json").read_bytes())
    verify_files(root, plan["data"])
    tape = load_spot(root)
    extra = supplementary(root, tape)
    bars, rates = history(root)
    result = {}
    for group, dates in STUDIES.items():
        first, end = map(midnight, dates)
        a, b = tape.index(first), tape.index(end)
        n = b-a
        if group == "past":
            # Use only the daily-kline spot rules where derivatives observations do not exist yet.
            schedules: dict[str, dict[int, Decision]] = {"same_clock_scale": {}, "rolling_pool_scale": {}}
            for i in range(a, b):
                frame = Screen(tape.bars[:, i-HISTORY:i], np.full(len(tape.symbols), HISTORY),
                               tape.symbols.index("BTCUSDT"))
                picks = frame.daily_flow(extra)
                for k, schedule in schedules.items():
                    schedule[i] = picks[k.removesuffix("_scale")]
        else:
            all_decisions = decisions(tape, first, end, extra)
            schedules = {k: all_decisions[k] for k in ("same_clock_scale", "rolling_pool_scale",
                                                       "spot_reserve", "position_scale")}
        for name, signals in schedules.items():
            for case in ("base", "stress"):
                stress = case == "stress"
                lag = CASES[case].lag
                weak = weak_days(tape, first, n, lag)
                gate = {i: (Decision((), ()) if weak[i-a+lag] else pick)
                        for i, pick in signals.items() if i+lag < b}
                full = simulate(tape, first, end, RULES[name], signals, CASES[case])
                gated = simulate(tape, first, end, RULES[name], gate, CASES[case])
                half = simulate(tape, first, end, RULES[name], signals, CASES[case], initial=RESERVE)
                exposure = gross_spot(tape, first, n, half)
                short = cover(first, bars, rates, exposure, stress)
                guard = cover(first, bars, rates, np.where(weak, exposure, 0.), stress)
                ledger = {
                    "first": first, "end": end, "spot": half, "gate": gated,
                    "always": short, "weak": guard, "summary": {
                        "full_spot": combined(full, None), "cash_gate": combined(gated, None),
                        "reserve_only": combined(half, None, float(RESERVE)),
                        "always": combined(half, short), "weak": combined(half, guard),
                    },
                }
                result.setdefault(group, {}).setdefault(name, {})[case] = ledger
    return result
