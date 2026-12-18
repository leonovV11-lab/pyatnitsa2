"""CLI for a checksummed offline hourly panel, with a fixed chronological split."""
import argparse
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean, median

import numpy as np

from research_adaptive_week import CASES, simulate_week
from research_hourly_signals import Drivers, screens, validate
from research_pullback import BTC, HOUR
from research_weekly import BUDGET, TARGET, WEEK, _instrument


def describe(rows: list[dict]) -> dict:
    if not rows or any(w["start"] != rows[0]["start"] + i * WEEK for i, w in enumerate(rows)):
        raise ValueError("Provide consecutive weeks")
    values = np.array([w["return_pct"] for w in rows])
    trades = [t for w in rows for t in w["trades"]]
    n = len(rows)
    rng = np.random.default_rng(591)
    starts = rng.integers(0, n, size=(5000, (n + 3)//4))
    indices = ((starts[:, :, None] + np.arange(4)) % n).reshape(5000, -1)[:, :n]
    ci = np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()
    counters: Counter = Counter()
    for w in rows:
        counters.update(w["counts"])
    gross = sum(t["gross"] for t in trades) * 100 / float(BUDGET) / n
    fees = sum(t["fees"] for t in trades) * 100 / float(BUDGET) / n
    average = fmean(values)
    return {"weeks": n, "entries": len(trades), "positive": int((values > 0).sum()),
            "empty": sum(w["entries"] == 0 for w in rows), "hits": sum(w["hit"] for w in rows),
            "average": average, "interval": ci, "median": float(median(values)), "best": float(max(values)),
            "worst": float(min(values)), "gross": gross, "fees": fees, "impact": gross - fees - average,
            "thin_weeks": sum(w["thin"] for w in rows), "wins": sum(t["net"] > 0 for t in trades),
            "worst_intraperiod_drawdown": max(w["drawdown_pct"] for w in rows),
            "exits": dict(Counter(t["reason"] for t in trades)), "counts": dict(counters)}


COHORTS = ("early", "development", "main", "fresh", "reserved")


def run(folder: Path, cohort: str) -> dict:
    if cohort not in COHORTS:
        raise ValueError("Unknown group")
    plan = json.loads((folder / "hourly-plan.json").read_bytes())

    def checked(filename: str) -> bytes:
        data = (folder / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != plan["hashes"][filename]:
            raise ValueError("Unexpected checksum for " + filename)
        return data

    def panel_for(key: str, only_btc: bool = False) -> dict[str, np.ndarray]:
        with np.load(io.BytesIO(checked(key + ".npz")), allow_pickle=False) as archive:
            return {s.replace("_", "/"): archive[s] for s in archive.files if not only_btc or s == "BTC_USDT"}

    key = cohort if cohort in ("fresh", "reserved", "early") else "core"
    panel = panel_for(key)
    rules = {s: _instrument(record) for s, record in json.loads(checked(key+"-rules.json")).items()}
    if set(panel) != set(rules) or any(r.venue != "binance" or r.symbol != s for s, r in rules.items()):
        raise ValueError("Incomplete or mismatched trading rules")
    first, end = plan["weeks"][cohort]
    if first >= end or (end-first) % WEEK:
        raise ValueError("Expected complete weeks")
    if cohort in ("fresh", "reserved"):
        if BTC in panel or set(panel).intersection(plan["base_symbols"]):
            raise ValueError("Overlapping groups")
        if cohort == "reserved" and set(panel).intersection(json.loads(checked("fresh-rules.json"))):
            raise ValueError("Duplicate reserved asset")
        panel.update(panel_for("core", only_btc=True))
    start = first - WEEK
    for symbol, bars in panel.items():
        i = (start - int(bars[0, 0])) // HOUR
        if i < 0:
            raise ValueError("Not enough history")
        panel[symbol] = bars[i:i + (end - start)//HOUR]
    validate(panel, start, end)
    drivers = Drivers(json.loads(checked("openinterest.json"))["rows"],
                      json.loads(checked("liquidation.json"))["rows"],
                      json.loads(checked("macro.json"))["events"])
    signals = screens(panel)
    retests = screens(panel, retests=True)
    models = {}
    for name, strategy in CASES.items():
        watch = retests if strategy.retest else signals
        windows = [simulate_week(panel, rules, watch, drivers, monday, strategy)
                   for monday in range(first, end, WEEK)]
        models[name] = {"weeks": windows, "summary": describe(windows)}
    # Diagnostic only. Assume every winning signal can use a separate full slot,
    # even if trades overlap, and ignore all losers. Never feed this into selection.
    ceilings = {}
    for name in ("full", "retest"):
        strategy = CASES[name]
        watch = retests if strategy.retest else signals
        upper = []
        for w in models[name]["weeks"]:
            monday = w["start"]
            gains = []
            for t in range(monday, monday + WEEK, HOUR):
                for signal in watch.get(t, ()):
                    if signal.accumulation:
                        single = simulate_week(panel, rules, {t: [signal]}, drivers, monday, strategy)
                        gains.append(max(0.0, single["return_pct"]))
            cap = sum(gains)
            if w["return_pct"] > cap + 1e-8:
                raise ValueError("Inconsistent isolated slot returns")
            upper.append(cap)
        ceilings[name] = upper
    return {"cohort": cohort, "assets": sorted(set(panel) - {BTC}), "start": first,
            "end": end, "models": models, "budget": float(BUDGET), "target": float(TARGET),
            "hindsight_only": ceilings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    args = parser.parse_args()
    json.dump(run(args.folder, args.cohort), sys.stdout, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
