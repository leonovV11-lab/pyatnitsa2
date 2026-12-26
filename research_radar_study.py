"""Offline predeclared chronological check after a minute-scale alert."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path
from statistics import fmean

import numpy as np

from research_crossspot_signals import Forecast
from research_crossspot_study import write_table
from research_pressure_study import checksums, write_json
from research_radar_book import simulate
from research_radar_data import BinancePanel, BybitPanel
from research_radar_events import Observation, scan, summarize, train

PRICES = {
    "no_cost": (0.0, 0.0),
    "lower_fee": (0.001, 0.0015),
    "base": (0.002, 0.0015),
    "stress": (0.003, 0.0025),
}


def paired(rows: list[Observation]):
    def distribution(values):
        seq = list(values)
        return {
            "n": len(seq),
            "positive": sum(v > 0 for v in seq),
            "mean_pct": 100 * fmean(seq) if seq else None,
            "median_pct": 100 * float(np.median(seq)) if seq else None,
        }

    # No substitution of a different symbol or a late entry for a missed fill.
    common = [r for r in rows if all(x.entry for x in (r.prompt, r.actual, r.slow))]

    def metric(source, fee, impact):
        return distribution(
            x.sell * (1 - impact) * (1 - fee) / (x.buy * (1 + impact) * (1 + fee)) - 1
            for x in source
        )

    costs = {k: metric((r.actual for r in common), *v) for k, v in PRICES.items()}
    delays = {
        k: metric((getattr(r, k) for r in common), *PRICES["base"])
        for k in ("prompt", "actual", "slow")
    }
    filled = [r for r in rows if r.actual.entry]
    all_fills = {k: metric((r.actual for r in filled), *v) for k, v in PRICES.items()}
    target = [r for r in filled if r.forecast.p_win is not None]

    def covered(r: Observation):
        lo, net, hi = r.forecast.q10, r.actual.net, r.forecast.q90
        if lo is None or net is None or hi is None:
            raise ValueError("missing distribution")
        return lo <= net <= hi

    def score(outcome, estimate):
        truth = [float(getattr(r.actual, outcome) > 0) for r in target]
        guess = [getattr(r.forecast, estimate) for r in target]
        return {
            "n": len(truth),
            "estimated": fmean(guess),
            "actual": fmean(truth),
            "brier": fmean((y - g) ** 2 for y, g in zip(truth, guess, strict=True)),
        }

    return {
        "all": len(rows),
        "common": len(common),
        "costs": costs,
        "delays": delays,
        "all_base_costs": all_fills,
        "states": {
            k: dict(Counter(getattr(r, k).state for r in rows))
            for k in ("prompt", "actual", "slow")
        },
        "net": score("net", "p_win") if target else None,
        "up": score("gross", "p_up") if target else None,
        "interval_coverage": fmean(covered(r) for r in target) if target else None,
    }


def forecast(row: Observation):
    return {
        "stamp": row.stamp,
        "asset": row.asset,
        "reference": row.reference,
        "turnover": row.turnover,
        "move": row.move,
        "fast": row.fast,
        "elevated": row.elevated,
        "self_up": row.self_up,
        "breadth": row.breadth,
        "group": row.group,
        **asdict(row.forecast),
        "accepted": row.forecast.accepted,
    }


def outcome(row: Observation, states: dict):
    result = {"stamp": row.stamp, "asset": row.asset}
    for attr in ("prompt", "actual", "slow"):
        fill = getattr(row, attr)
        result.update(
            {
                f"{attr}_{k}": getattr(fill, k)
                for k in ("state", "entry", "exit", "buy", "sell", "gross", "net")
            }
        )
    return {**result, **states}


def study(panel, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    rows, assets, census = scan(panel)
    choices, models = train(rows, panel.start, panel.end)
    del rows
    stats = summarize(census, assets, choices)
    counts = Counter(row.stamp for row in choices)
    labels = ["available", "comparable", "up", "above", "crossed"]
    write_table(
        out / "coverage.csv.gz",
        (
            {
                "stamp": panel.start + i * 60,
                **dict(zip(labels, x, strict=True)),
                "observations": counts[panel.start + i * 60],
            }
            for i, x in enumerate(census)
        ),
        ["stamp", *labels, "observations"],
    )
    write_table(out / "assets.csv", assets, list(assets[0]))
    write_table(out / "training.csv", models, list(models[0]))
    cols = [
        "stamp",
        "asset",
        "reference",
        "turnover",
        "move",
        "fast",
        "elevated",
        "self_up",
        "breadth",
        "group",
        *(f.name for f in fields(Forecast)),
        "accepted",
    ]
    write_table(out / "forecasts.csv.gz", (forecast(r) for r in choices), cols)
    print(panel.venue, "forward observations", len(choices), flush=True)
    modes = {}
    states = {}
    for mode in ("primary", "ungated"):
        book = simulate(choices, panel.start, panel.end, gate=mode == "primary")
        dest = out / mode
        dest.mkdir()
        write_table(
            dest / "trades.csv",
            book.trades,
            [
                "asset",
                "stamp",
                "entry_at",
                "exit_at",
                "exit",
                "quantity",
                "cost",
                "buy_mid",
                "sell_mid",
                "gross",
                "fees",
                "impact",
                "pnl",
                "net_pct",
            ],
        )
        for name, series in (("days", book.days), ("weeks", book.weeks)):
            write_table(dest / (name + ".csv"), series, list(series[0]))
        np.savez_compressed(
            dest / "clock.npz", nav=book.nav, cash=book.cash, active=book.active
        )
        states[mode] = book.states
        modes[mode] = book.summary
        chosen = [r for i, r in enumerate(choices) if book.states[i] == "bought"]
        modes[mode]["selected"] = paired(chosen)
        del book
    columns = [
        "stamp",
        "asset",
        *(
            f"{arm}_{k}"
            for arm in ("prompt", "actual", "slow")
            for k in ("state", "entry", "exit", "buy", "sell", "gross", "net")
        ),
        *states.keys(),
    ]
    write_table(
        out / "outcomes.csv.gz",
        (
            outcome(r, {k: st[i] for k, st in states.items()})
            for i, r in enumerate(choices)
        ),
        columns,
    )
    report = {
        "venue": panel.venue,
        "start": panel.start,
        "end": panel.end,
        "inputs": panel.evidence,
        "panel": stats,
        "accepted_groups": sum(m["accepted"] for m in models),
        "groups": len(models),
        "diagnostics": paired(choices),
        "accounts": modes,
    }
    write_json(out / "summary.json", report)
    write_json(out / "hashes.json", checksums(out))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("december", type=Path)
    parser.add_argument("bybit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for panel in (BinancePanel(args.previous, args.december), BybitPanel(args.bybit)):
        report = study(panel, args.out / panel.venue)
        print(
            panel.venue,
            [
                (m, b["entries"], b["net_pct"], b["target_weeks"])
                for m, b in report["accounts"].items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
