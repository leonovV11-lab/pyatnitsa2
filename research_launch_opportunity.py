"""Hindsight diagnostic ONLY: rank by actual future profit. Never a forecast.

python research_launch_opportunity.py ROOT
Each week is independent with the same starting cash and exits fully inside
it. This is one attainable path with perfect information, NOT an optimal
upper bound. Never export hindsight-selected trades as signals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research_launch_book import Account
from research_launch_model import groups
from research_launch_panel import WEEK, load_week, mark_data, monday
from research_launch_paths import WINDOW
from research_launch_recovery import SPANS, tape_choice
from research_launch_study import table
from research_launch_tail import write
from research_launch_world import verify


def hindsight(rows, universe, duration):
    if universe not in ("eligible", "liquid") or duration not in (WEEK, 6 * 288):
        raise ValueError("invalid isolated period")
    realized = rows["net"]
    if np.any(~np.isfinite(realized)) or np.any((rows["entry"] < 0) & (realized != 0)):
        raise ValueError("invalid realized result")
    ex_post = realized * np.minimum(100.0, rows["turnover"] * 0.001)
    valid = (ex_post > 0) & (rows["tick"].astype(np.int64) + WINDOW < duration)
    if universe == "eligible":
        valid &= rows["eligible"]
    members = np.flatnonzero(valid)
    times = rows["tick"][members]
    result = {}
    for section in groups(times):
        index = members[section]
        order = np.lexsort((rows["asset"][index], -ex_post[index]))
        result[int(times[section.start])] = index[order].tolist()
    return result


def compare(rows):
    complete = [r for r in rows if r["complete"]]
    arr = np.array([r["return"] for r in complete])
    if not len(arr):
        return {"weeks": 0, "hits": 0}
    return {
        "weeks": len(arr),
        "hits": int((arr >= 0.05).sum()),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "median_fills": float(np.median([r["trades"] for r in complete])),
    }


def run(root, spans=SPANS):
    out = root / "opportunity11"
    out.mkdir(exist_ok=True)
    data = []
    max_error = 0.0
    metrics = {}
    for first, stop in spans:
        if (first, stop) not in SPANS:
            raise ValueError("unregistered dates")
        begin = len(data)
        panel = root / tape_choice(first)
        days = 6 if first == 103 else 7
        for w in range(first, stop):
            rows = load_week(panel, w)
            prices = mark_data(panel, w)
            for domain in ("eligible", "liquid"):
                ranking = hindsight(rows, domain, days * 288)
                b = Account("full", w, w + 1, days=days)
                b.advance(w, rows, prices, ranking)
                a = b.totals()
                result = verify(panel, [(w, rows, ranking)], b, a, w, w + 1)
                max_error = max(max_error, result["max_error"])
                if a["trades"] != a["winning_trades"]:
                    raise AssertionError("oracle selected a nonpositive fill")
                data.append(
                    {
                        "week": monday(w),
                        "complete": days == 7,
                        "uses_future": True,
                        "universe": domain,
                        **{
                            k: a[k]
                            for k in (
                                "trades",
                                "gross",
                                "fees",
                                "impact",
                                "pnl",
                                "final",
                                "return",
                                "drawdown",
                                "peak_slots",
                                "mean_exposure",
                            )
                        },
                    }
                )
        metrics[str(first)] = {
            k: compare([r for r in data[begin:] if r["universe"] == k])
            for k in ("eligible", "liquid")
        }
        print(first, metrics[str(first)], flush=True)
    suffix = "" if tuple(spans) == SPANS else "_partial"
    table(out / ("hindsight" + suffix + ".csv"), data)
    write(
        out / ("summary" + suffix + ".json"),
        {"periods": metrics, "uses_future": True, "max_error": max_error},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
