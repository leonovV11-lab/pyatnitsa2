"""Reproduce the weekly factor study using local, checksummed public market files."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from research_pullback import BTC, Hour
from research_weekly import BAR, BUDGET, LOOKBACK, TARGET, WEEK, _instrument
from research_weekly_factors import (
    ETH,
    Outcome,
    candidates,
    context,
    evaluate,
    optimism,
)
from research_weekly_retest import describe


def _interval(values: list[float]) -> list[float]:
    """Descriptive circular four-week block bootstrap, same indices for paired series."""
    n = len(values)
    rng = np.random.default_rng(411)
    starts = rng.integers(0, n, size=(5000, (n + 3)//4))
    indices = ((starts[:, :, None] + np.arange(4)) % n).reshape(5000, -1)[:, :n]
    return np.quantile(np.asarray(values)[indices].mean(axis=1), [.025, .975]).tolist()


def _report(models: dict[str, list[dict]], diagnostics: list[dict], sizes: list[int]) -> dict:
    full = models["full"]
    views = {}
    for model, records in models.items():
        stats = describe(records)
        if [r["start"] for r in records] != [r["start"] for r in full]:
            raise ValueError("Unpaired calendars")
        difference = [a["return_pct"] - b["return_pct"] for a, b in zip(full, records, strict=True)]
        stats.update(interval=_interval([r["return_pct"] for r in records]),
                     delta=math.fsum(difference) / len(records), delta_interval=_interval(difference),
                     selected=sum(len(r["watch"]) for r in records))
        views[model] = {"summary": stats, "weeks": records}
    return {"models": views, "diagnostics": diagnostics, "symbols": sizes}


def _week(now: int, panel: dict, spot: dict, rules: dict, futures: dict, events: list,
          past: list[Outcome], venue: str, extra: set[str], scoring: bool,
          shadow: list[dict]) -> tuple[dict, list, int, list]:
    anchors = (BTC, ETH)

    def window(rows: list, ahead: bool = False) -> list:
        i = (now - rows[0][0]) // BAR
        if i < LOOKBACK:
            raise ValueError("Incomplete history")
        return rows[i:i+42] if ahead else rows[i-LOOKBACK:i]

    def bars(rows: list, ahead: bool = False) -> list[Hour]:
        return [Hour(*r[:7]) for r in window(rows, ahead)]

    ref = {s: bars(spot[s]) for s in anchors}
    common = context(now, ref, futures, events)
    benchmarks = {s: bars(panel[s]) for s in anchors}
    correction = optimism(shadow, now)

    def run(universe: dict, score: bool) -> tuple[dict, list[Outcome], int]:
        history = {s: bars(rows) for s, rows in universe.items()}
        flow = {s: [(r[0], r[6], r[7]) for r in window(spot[s])[-6:]] for s in universe}
        pool = candidates(history, flow, benchmarks, common)
        tape = {s: bars(rows, True) for s, rows in universe.items()}
        results, labels = evaluate(past, history, pool, tape, rules, decision=now,
                                   venue=venue, score=score, learn=True, correction=correction)
        return results, labels, len(pool)

    # Neither cohort consumes labels from this week.
    if scoring and extra:
        observed = {s: spot[s] for s in sorted(extra | {BTC})}
        results, labels, count = run(observed, True)
        main, update, _ = run(panel, True)
    else:
        results, labels, count = run(panel, scoring)
        update = labels
        main = results
    if scoring:
        shadow.append(main["full"])
    return results, labels, count, update


def replay(folder: Path, venue: str, *, transfer: str | None = None) -> dict:
    """The transfer cohort is only scored, never used to update the Binance model."""
    if (venue not in ("okx", "binance") or (transfer and venue != "binance")
            or transfer not in (None, "extra", "reserved")):
        raise ValueError("Unexpected test venue")
    plan = json.loads((folder / "protocol.json").read_bytes())

    def read(name: str) -> dict:
        raw = (folder / (name + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != plan["hashes"][name]:
            raise ValueError("Checksum failed: " + name)
        return json.loads(raw)

    first, test, end = (plan[k] for k in ("early", "evaluation", "end"))
    if first >= test or test >= end or (test - first) % WEEK or (end - test) % WEEK:
        raise ValueError("Expected complete training and test weeks")
    spot = read("baseline")
    anchors = (BTC, ETH)
    rules = {s: _instrument(row) for s, row in read("rules").items()}
    extra = set(plan[transfer]) if transfer else set()
    if transfer:
        if not extra or extra & set(spot):
            raise ValueError("Transfer symbols must be new")
        if transfer == "reserved":
            if extra.intersection(plan["extra"]):
                raise ValueError("Overlapping transfer cohorts")
            rules.update({s: _instrument(row) for s, row in read("reserved_rules").items() if s in extra})
        spot.update({s: rows for s, rows in read(transfer).items() if s in extra})
        if not extra.issubset(spot):
            raise ValueError("Missing transfer data")
    futures = read("derivatives")
    events = read("fed")["events"]
    past: list[Outcome] = []
    shadow: list[dict] = []
    models: dict[str, list[dict]] = {}
    diagnostics, sizes = [], []
    for start, finish, suffix in ((first, test, "early"), (test, end, "late")):
        warm = start - LOOKBACK * BAR
        if venue == "okx":
            snapshot = read("okx_" + suffix)
            panel = snapshot["spot"]
            rules = {s: _instrument(row) for s, row in snapshot["rules"].items()}
        else:
            panel = {s: rows for s, rows in spot.items() if s not in extra and rows[0][0] <= warm}
        if not all(s in panel for s in anchors):
            raise ValueError("Missing benchmarks")
        if any(s not in spot or s not in rules or rules[s].symbol != s or rules[s].venue != venue
               for s in set(panel) | extra):
            raise ValueError("Missing flow or incorrect trading rules")
        sizes.append(len(panel) if not transfer or start == first else len(extra))
        for now in range(start, finish, WEEK):
            results, labels, count, update = _week(now, panel, spot, rules, futures, events,
                                                   past, venue, extra if now >= test else set(),
                                                   now >= test - 26*WEEK, shadow)
            if now >= test:
                for name, result in results.items():
                    models.setdefault(name, []).append(result)
                # With no reinvestment each slot is capped at one fifth of principal.
                # This hindsight bound is for diagnostics only, never a predictor.
                ideal = None
                if len(labels) == count:
                    gains = [r.contribution for r in labels if r.contribution > 0]
                    ideal = math.fsum(sorted(gains, reverse=True)[:5])
                    if results["full"]["return_pct"] > ideal + 1e-8:
                        raise ValueError("Inconsistent per-slot accounting")
                diagnostics.append({"decision": now, "candidates": count, "hindsight_pct": ideal,
                                    "training_rows": len(past), "new_training_rows": len(update)})
            past.extend(update)
    return _report(models, diagnostics, sizes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cohort", choices=("okx", "binance", "extra", "reserved"), required=True)
    args = parser.parse_args()
    venue = "okx" if args.cohort == "okx" else "binance"
    transfer = args.cohort if args.cohort in ("extra", "reserved") else None
    record = replay(args.folder, venue, transfer=transfer)
    record.update(cohort=args.cohort, venue=venue, target=float(TARGET), budget=float(BUDGET))
    json.dump(record, sys.stdout, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
