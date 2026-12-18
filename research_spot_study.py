"""Compare predeclared spot strategies on complete, non-overlapping Moscow weeks."""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import fmean, median

import numpy as np

from research_spot_portfolio import BUDGET, CASES, DAY, midnight, simulate
from research_spot_signals import CANDIDATES, REVISED, RULES, decisions
from research_spot_sources import load_spot, supplementary, verify_files

PERIODS = {
    "design": ("2019-01-07", "2022-01-03"),
    "validation": ("2022-01-03", "2024-12-30"),
    "test": ("2024-12-30", "2026-12-14"),
}


def resample(n: int) -> np.ndarray:
    """Shared circular eight-week blocks for paired comparisons, descriptive only."""
    generator = np.random.default_rng(20261218)
    first = generator.integers(0, n, size=(5000, (n+7)//8))
    return ((first[:, :, None]+np.arange(8)) % n).reshape(5000, -1)[:, :n]


def interval(logs: np.ndarray, indices: np.ndarray) -> list[float]:
    means = logs[indices].mean(axis=1)
    return (100*np.expm1(np.quantile(means, [.025, .975]))).tolist()


def summarize(out: dict, reference: dict, indices: np.ndarray) -> dict:
    weeks, trades = out["weeks"], out["trades"]
    n = len(weeks)
    if (n < 2 or indices.shape[1] != n or any("partial_days" in w for w in weeks)
            or [w["start"] for w in weeks] != [w["start"] for w in reference["weeks"]]
            or any(w["start"]-weeks[0]["start"] != i*DAY*7 for i, w in enumerate(weeks))):
        raise ValueError("Non-comparable weeks")
    values = np.asarray([w["pct"] for w in weeks])
    logs = np.log1p(values/100)
    benchmark = np.log1p(np.asarray([w["pct"] for w in reference["weeks"]])/100)
    parts = {k: math.fsum(w[k] for w in weeks) for k in ("net", "gross", "cost")}
    if not math.isclose(math.expm1(logs.sum()), parts["net"]/float(BUDGET), abs_tol=1e-8):
        raise ValueError("Weekly returns do not compound to ending equity")
    if len(trades) != sum(w["entries"] for w in weeks):
        raise ValueError("Mismatched paired entries and exits/marks")
    best_trade = max(trades, key=lambda x: x["net"], default={"net": 0.0, "symbol": ""})
    return {
        "weeks": n, "buys": len(trades), "sales": sum(w["exits"] for w in weeks),
        "wins": sum(t["net"] > 0 for t in trades), "marks": sum(w["marks"] for w in weeks),
        "hits": sum(w["hit"] for w in weeks), "fixed_hits": sum(w["initial_hit"] for w in weeks),
        "positive": int((values > 0).sum()), "cash": sum(w["exposed"] == 0 for w in weeks),
        "daily_exposure": 100*fmean(w["exposed"]/7 for w in weeks),
        "rejects": sum(w["rejects"] for w in weeks), "lost": sum(w["lost"] for w in weeks),
        "average": fmean(values), "geometric": 100*math.expm1(fmean(logs)), "median": median(values),
        "best": float(values.max()), "worst": float(values.min()), "drawdown": out["drawdown"],
        "without_best": 100*math.expm1((math.fsum(logs)-max(logs))/(n-1)),
        "parts": parts, "total": 100*parts["net"]/float(BUDGET),
        "best_trade": best_trade["symbol"], "best_contribution": 100*best_trade["net"]/float(BUDGET),
        "interval": interval(logs, indices), "relative_interval": interval(logs-benchmark, indices),
        "relative_geometric": 100*math.expm1(fmean(logs-benchmark)),
    }


def select(results: dict, candidates: tuple[str, ...] = CANDIDATES) -> dict:
    """Only the validation fold can choose the primary rule for the next period."""
    if results["period"] != "validation" or results["survivors_only"]:
        raise ValueError("Use the full historical validation cohort for selection")
    scores = {}
    for key in candidates:
        base, stress = [results["models"][key][k]["summary"] for k in ("base", "stress")]
        score = min(base["without_best"], stress["without_best"])
        eligible = (score > 0 and min(base["buys"], stress["buys"]) >= 8
                    and max(base["drawdown"], stress["drawdown"]) < 40)
        scores[key] = {"score": score, "eligible": eligible}
    eligible_names = [k for k in candidates if scores[k]["eligible"]]
    return {"selected": max(eligible_names, key=lambda k: scores[k]["score"], default=None),
            "leader": max(candidates, key=lambda k: scores[k]["score"]), "scores": scores}


def run(folder: Path, period: str, survivors_only: bool = False) -> dict:
    plan = json.loads((folder/"edge-plan.json").read_bytes())
    verify_files(folder, plan["data"])
    tape = load_spot(folder, survivors_only)
    start, end = map(midnight, PERIODS[period])
    n = (end-start)//(7*DAY)
    observations = supplementary(folder, tape) if period != "design" else None
    signals = decisions(tape, start, end, observations)
    result = {"period": period, "first": start, "end": end, "assets": list(tape.symbols),
              "survivors_only": survivors_only, "models": {}, "coverage": {}}
    if observations is not None:
        sl = slice(tape.index(start), tape.index(end))
        result["coverage"] = {
            "days": n*7,
            "all_12_complete_flows": int(np.isfinite(observations.spot[sl]+observations.perp[sl]).all(axis=1).sum()),
            "all_3_complete_positions": int(np.isfinite(observations.crowd[sl]).all(axis=(1, 2)).sum()),
        }
    indices = resample(n)
    for name in signals:
        rows = {}
        for case, fees in CASES.items():
            ledger = simulate(tape, start, end, RULES[name], signals[name], fees)
            rows[case] = ledger
        result["models"][name] = rows
    for model in result["models"].values():
        for k, ledger in model.items():
            ledger["summary"] = summarize(ledger, result["models"]["btc"][k], indices)
    if period == "validation" and not survivors_only:
        result["choice"] = select(result)
        result["revision"] = select(result, REVISED)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--period", choices=list(PERIODS), required=True)
    parser.add_argument("--survivors-only", action="store_true", help="Bias diagnostic, never used for selection")
    args = parser.parse_args()
    json.dump(run(args.folder, args.period, args.survivors_only), sys.stdout, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()
