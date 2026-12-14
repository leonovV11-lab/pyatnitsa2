"""Offline diagnostic on public candles; no keys, accounts, or execution APIs."""

import argparse
import csv
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

from early_strategy import HISTORY, STEP, Candle, early_candidate

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
FIRST = int(datetime(2025, 7, 1, tzinfo=timezone.utc).timestamp())
SPLIT = int(datetime(2025, 10, 1, tzinfo=timezone.utc).timestamp())
END = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
DAY = 86400
EXIT_BARS = 8


def load_bars(folder, symbol):
    result = []
    opens = []
    for month in range(7, 13):
        name = f"{symbol}-15m-2025-{month:02}"
        with ZipFile(folder / f"{name}.zip") as archive, archive.open(f"{name}.csv") as item:
            rows = csv.reader(line.decode("utf-8") for line in item)
            for x in rows:
                ts = int(x[0])
                scale = 1_000_000 if ts > 10**14 else 1000
                t, remainder = divmod(ts, scale)
                if remainder or t != FIRST + len(result) * STEP:
                    raise ValueError(f"{symbol}: missing, duplicate or unaligned candle at {ts}")
                o, high, low, close, volume = map(float, x[1:6])
                if not low <= o <= high:
                    raise ValueError(f"{symbol}: inconsistent candle at {ts}")
                result.append(Candle(t, high, low, close, close * volume))
                opens.append(o)
    if FIRST + len(result) * STEP != END:
        raise ValueError(f"{symbol}: incomplete coverage")
    return result, opens


def precompute(bars):
    cache = {"early": {}, "impulse_reference": {}, "cash": {}}
    btc = bars[SYMBOLS[0]]
    for i in range(HISTORY, len(btc)):
        window_btc = btc[i-HISTORY:i]
        early, impulse = [], []
        for symbol in SYMBOLS:
            window = bars[symbol][i-HISTORY:i]
            idea = early_candidate(symbol.replace("USDT", "/USDT"), window,
                                   window_btc, as_of=bars[symbol][i].start)
            if idea:
                early.append((idea.rank, symbol))
            # Fixed reference rule, not the legacy production pipeline.
            change = window[-1].close / window[-5].close - 1
            if (change >= 0.014 and window[-1].turnover >=
                    1.5 * median(x.turnover for x in window[:-4])):
                impulse.append((change, symbol))
        for mode, raw in (("early", early), ("impulse_reference", impulse)):
            if raw:
                cache[mode][i + 1] = tuple(s for _, s in sorted(raw, key=lambda x: (-x[0], x[1])))
    return cache


def simulate(opens, signals, start, end, per_side_cost, allocation=0.25):
    """Fixed 2h exits; mark to conservative liquidation value each close."""
    if not 0 <= per_side_cost < 1 or not 0 < allocation <= 1:
        raise ValueError("invalid cost or allocation")
    first = (start - FIRST) // STEP
    last = (end - FIRST) // STEP
    if not 0 <= first < last or (last-first) % (DAY // STEP):
        raise ValueError("invalid window")
    cash = 100.0
    position = None
    curve = [cash]
    daily = [cash]
    fills = 0
    for i in range(first, last):
        if position and position[2] == i:
            symbol, qty, _ = position
            cash += qty * opens[symbol][i] * (1-per_side_cost)
            position = None
        # Reject signals known before the test window; never pick a new
        # trade that cannot finish within the test window.
        if position is None and i > first and i + EXIT_BARS < last and signals.get(i):
            symbol = signals[i][0]
            debit = cash * allocation
            qty = debit / (opens[symbol][i] * (1+per_side_cost))
            cash -= debit
            position = symbol, qty, i + EXIT_BARS
            fills += 1
        equity = cash
        if position:
            symbol, qty, _ = position
            equity += qty * opens[symbol][i] * (1-per_side_cost)
        curve.append(equity)
        if (i - first + 1) % (DAY // STEP) == 0:
            daily.append(equity)
    closes = np.array(daily)
    ret = closes[1:] / closes[:-1] - 1
    marks = np.array(curve)
    drawdown = 1 - marks / np.maximum.accumulate(marks)
    start_day = datetime.fromtimestamp(start, timezone.utc).date()
    return {
        "trades": fills,
        "days": len(ret),
        "net_pct": 100 * (closes[-1] / closes[0] - 1),
        "mean_day_pct": 100 * float(ret.mean()),
        "median_day_pct": 100 * float(np.median(ret)),
        "worst_day_pct": 100 * float(ret.min()),
        "worst_day_utc": str(start_day + timedelta(days=int(ret.argmin()))),
        "best_day_pct": 100 * float(ret.max()),
        "best_day_utc": str(start_day + timedelta(days=int(ret.argmax()))),
        "losing_days": int((ret < -1e-12).sum()),
        "zero_days": int((np.abs(ret) <= 1e-12).sum()),
        "days_ge_1_pct": int((ret >= 0.01 - 1e-12).sum()),
        "days_ge_10_pct": int((ret >= 0.10 - 1e-12).sum()),
        "max_drawdown_15m_marks_pct": 100 * float(drawdown.max()),
    }, ret


def block_bootstrap(returns, runs, seed=261215, block=7):
    """Resample sequences of measured days. Not fresh market data."""
    n = len(returns)
    if not 1 <= block <= n or runs <= 0:
        raise ValueError("invalid bootstrap specification")
    rng = np.random.default_rng(seed)
    means = np.empty(runs)
    blocks = math.ceil(n / block)
    offsets = np.arange(block)
    for begin in range(0, runs, 20_000):
        stop = min(begin + 20_000, runs)
        anchors = rng.integers(0, n, size=(stop-begin, blocks, 1))
        indexes = ((anchors + offsets) % n).reshape(stop-begin, -1)[:, :n]
        means[begin:stop] = returns[indexes].mean(axis=1)
    return {
        "runs": runs, "block_days": block, "seed": seed,
        "mean_day_pct_resample_interval": [float(x) for x in np.quantile(means * 100, [0.025, 0.975])],
        "share_of_paths_positive_mean": float((means > 0).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1_000_000)
    args = parser.parse_args()
    pairs = {symbol: load_bars(args.archive_dir, symbol) for symbol in SYMBOLS}
    plans = precompute({symbol: p[0] for symbol, p in pairs.items()})
    opens = {symbol: p[1] for symbol, p in pairs.items()}
    result = {"mode": "paper_only", "bars": sum(len(values) for values in opens.values()), "runs": []}
    for mode, signals in plans.items():
        for label, start, end in (("reference", FIRST, SPLIT), ("held_out", SPLIT, END)):
            for per_side_cost in (0.0, 0.00175, 0.0035):
                stats, returns = simulate(opens, signals, start, end, per_side_cost)
                stats.update({"policy": mode, "window": label, "per_side_cost": per_side_cost})
                if mode != "cash" and label == "held_out" and per_side_cost == 0.00175:
                    stats["bootstrap"] = block_bootstrap(returns, args.bootstrap)
                result["runs"].append(stats)
    result["allocation_sensitivity"] = []
    for mode in ("early", "impulse_reference"):
        for allocation in (0.10, 0.50, 1.00):
            stats, _ = simulate(opens, plans[mode], SPLIT, END, 0.00175, allocation)
            result["allocation_sensitivity"].append({
                "policy": mode, "allocation": allocation, **stats,
            })
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
