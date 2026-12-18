"""Run an offline two-leg replay on immutable hourly snapshots."""
import argparse
import hashlib
import io
import json
import math
import sys
from dataclasses import asdict
from decimal import Decimal as D
from pathlib import Path
from statistics import fmean, median

import numpy as np

from research_carry import CASES, FRACTION, SO, Market, Terms, funding, replay, validate
from research_pullback import HOUR
from research_session import BUDGET
from research_weekly import WEEK


def summarize(ledger: dict) -> dict:
    rows = ledger["weeks"]
    n = len(rows)
    if n < 2 or any(w["start"] != rows[0]["start"] + j*WEEK for j, w in enumerate(rows)):
        raise ValueError("Need consecutive full weeks")
    values = np.asarray([w["return_pct"] for w in rows])
    random = np.random.default_rng(4118)
    base = random.integers(0, n, size=(5000, (n+3)//4))
    indices = ((base[:, :, None] + np.arange(4)) % n).reshape(5000, -1)[:, :n]
    low, high = np.quantile(values[indices].mean(axis=1), [.025, .975])
    parts = {k: math.fsum(w[k] for w in rows) for k in ("funding", "basis", "cost", "net")}
    if not math.isclose(parts["net"], parts["funding"] + parts["basis"] - parts["cost"], abs_tol=1e-7):
        raise ValueError("Funding, spread and cost attribution mismatch")
    nav_peak = float(BUDGET)
    drawdown = 0.0
    for w in rows:
        nav_peak = max(nav_peak, w["end_nav"])
        drawdown = max(drawdown, 100*(1-w["end_nav"]/nav_peak))
    return {"weeks": n, "entries": len(ledger["trades"]), "hits": sum(w["hit"] for w in rows),
            "positive": int((values > 0).sum()), "cash": sum(not w["last_symbol"] for w in rows),
            "average": fmean(values), "median": float(median(values)), "best": float(values.max()),
            "worst": float(values.min()), "interval": [float(low), float(high)],
            "excluding_best": float(values.sum()-values.max())/(n-1),
            "total_pct": 100*parts["net"]/float(BUDGET), "fixed_hits": sum(w["fixed_hit"] for w in rows),
            "fixed_average": fmean(w["fixed_pct"] for w in rows), "parts": parts,
            "peak_short_ratio": max(w["peak_short_ratio"] for w in rows),
            "week_close_drawdown_pct": drawdown, "max_in_week_pct": max(w["drawdown_pct"] for w in rows),
            "payments": sum(w["payments"] for w in rows),
            "proxy": sum(w["estimated_marks"] for w in rows),
            "guards": sum(t["reason"] == "margin_guard" for t in ledger["trades"])}


def credit_reference(markets: dict[str, Market], n: int) -> list[float]:
    """Hindsight benchmark for one Monday entry, fixed size and zero costs.

    Even a clairvoyant pick receives only the positive settlements of one pair.
    No spread PnL. This is not a bound for switching pairs or carrying inventory.
    """
    estimates = []
    for week in range(n):
        i = 168 + week*168 + 1
        j = 165 + (week+1)*168 - 1
        best = 0.0
        for market in markets.values():
            events = market.rates[i:j]
            credits = np.maximum(0, events[:, 0]) @ events[:, 1]
            best = max(best, float(credits/market.bars[i, SO]))
        estimates.append(100*float(FRACTION)*best)
    return estimates


def switching_reference(markets: dict[str, Market], n: int) -> list[float]:
    """Hindsight only. Rebalance to 40% of NAV at every settlement at zero cost.

    No basis PnL. The reference assumes we know the best positive rate in advance.
    Never use this for ranking or for estimating the return of a fixed-quantity pair.
    """
    best = np.zeros(168*n)
    for market in markets.values():
        rates = market.rates[165:, 0]
        if rates.shape != best.shape:
            raise ValueError("Incomplete weeks for rate comparison")
        np.maximum(best, rates, out=best)
    return [100*math.expm1(math.fsum(np.log1p(row * float(FRACTION)))) for row in best.reshape(n, 168)]


def load_group(folder: Path, group: str) -> tuple[dict[str, Market], int, int]:
    spec = json.loads((folder/"carry-plan.json").read_bytes())
    if spec["frozen"] != {n: asdict(p) for n, p in CASES.items()} or D(spec["budget"]) != BUDGET:
        raise ValueError("Settings changed since snapshot")
    source, first, end = spec["cohorts"][group]
    if source not in ("main", "extra", "new", "early", "pooled", "hold"):
        raise ValueError("Unexpected group")
    start = first-WEEK+3*HOUR

    def checked(filename: str) -> bytes:
        data = (folder/filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["hashes"][filename]:
            raise ValueError("Unexpected checksum for " + filename)
        return data

    terms = json.loads(checked("terms.json"))
    prefix = source + "-" if source in ("early", "hold") else ""
    rates = json.loads(checked(prefix + "rates.json"))["rows"]
    markets = {}
    sources = ("main", "extra", "new") if source == "pooled" else (source,)
    spots = {}
    cadence = {}
    for part in sources:
        with np.load(io.BytesIO(checked(part + "-spot.npz")), allow_pickle=False) as spot:
            if sorted(spot.files) != sorted(spec["symbols"][part]) or set(spots).intersection(spot.files):
                raise ValueError("Unexpected or duplicate assets")
            for sym in spot.files:
                spots[sym] = spot[sym]
                cadence[sym] = spec["nominal_hours"][part]*HOUR
    with np.load(io.BytesIO(checked(prefix + "perps.npz")), allow_pickle=False) as perps:
        for sym in sorted(spots):
            cash, contract = spots[sym], perps[sym]
            cash = cash[(cash[:, 0] >= start) & (cash[:, 0] < end)]
            contract = contract[(contract[:, 0] >= start) & (contract[:, 0] < end)]
            if not np.array_equal(cash[:, 0], contract[:, 0]):
                raise ValueError("Unpaired instruments")
            bars = np.column_stack((cash, contract[:, 1:]))
            validate(bars, start, end)
            matrix = funding(bars, rates[sym])
            missing = (bars[:, 0] % cadence[sym] == 0) & (matrix[:, 1] == 0)
            if set(bars[missing, 0].tolist()) != {t for t in spec["gaps"][prefix+sym] if start <= t < end}:
                raise ValueError("Unacknowledged gap in funding")
            markets[sym] = Market(bars, matrix, Terms(**{k: D(v) for k, v in terms[sym].items()}))
    return markets, first, end


def study(folder: Path, group: str) -> dict:
    markets, first, end = load_group(folder, group)
    output = {"group": group, "assets": sorted(markets), "first": first, "end": end,
              "credit_reference": credit_reference(markets, (end-first)//WEEK), "cases": {}}
    for name, policy in CASES.items():
        ledger = replay(markets, first, end, policy)
        ledger["summary"] = summarize(ledger)
        output["cases"][name] = ledger
    output["switching_reference"] = switching_reference(markets, (end-first)//WEEK)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--group", required=True, help="Name from the snapshot's cohorts mapping")
    args = parser.parse_args()
    json.dump(study(args.folder, args.group), sys.stdout, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
