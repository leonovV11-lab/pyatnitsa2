"""Independent replays of raw candles, warning times, realized cash and marks.

python research_launch_verify.py paths RAW PANEL OUTPUT.json --first 0 --stop 52
python research_launch_verify.py cash PANEL MODELS RESULTS
"""

from __future__ import annotations

import argparse
import csv
import json
from math import isclose
from pathlib import Path

import numpy as np

from research_launch_check_book import audit
from research_launch_check_features import reference as reference_features
from research_launch_check_paths import reference as reference_path
from research_launch_features import snapshot
from research_launch_model import ARMS, inputs, load_predictions
from research_launch_panel import (
    COLUMNS,
    STEP,
    WEEK,
    Archive,
    load_week,
    mark_data,
    monday,
    read_npz,
)
from research_launch_paths import WINDOW


def audit_week(w, rows, ids, x):
    """Rebuild past slices without the following bars. Check paths one at a time."""
    sampled = 0
    maximum = 0.0
    checks = 0
    liquid = 0
    count = 0
    for j, offset in enumerate(range(0, WEEK, STEP)):
        history = x[offset : offset + WEEK]
        cut = WEEK + offset
        snapshots = snapshot(history)
        mask = snapshots["market"]
        use = np.flatnonzero(rows["tick"] == offset)
        np.testing.assert_array_equal(ids[mask], rows["asset"][use])
        np.testing.assert_array_equal(
            snapshots["eligible"][mask], rows["eligible"][use]
        )
        np.testing.assert_array_equal(
            snapshots["r4h"][mask] > 0.0075 + 1e-14, rows["late"][use]
        )
        np.testing.assert_array_equal(history[-1, mask, 3], rows["reference"][use])
        np.testing.assert_allclose(
            history[-12:, mask, 5].sum(axis=0), rows["turnover"][use], rtol=1e-14
        )
        np.testing.assert_allclose(
            np.column_stack([snapshots[k][mask] for k in COLUMNS]),
            rows["features"][use],
            atol=1e-12,
            rtol=0,
        )
        liquid += len(use)
        if not len(use):
            continue
        cols = np.flatnonzero(mask)
        # Fixed schedule, selected without any knowledge of future labels.
        if j in (0, 17, 41):
            idx = int(cols[((w + 16) * 73 + j * 11) % len(cols)])
            expected = reference_features(history, idx)
            for name, value in expected.items():
                diff = abs(float(value) - float(snapshots[name][idx]))
                if not diff <= 1e-9:
                    raise AssertionError(
                        (
                            w,
                            offset,
                            idx,
                            name,
                            float(value),
                            float(snapshots[name][idx]),
                        )
                    )
                maximum = max(maximum, diff)
                checks += 1
            sampled += 1
        for lag, prefix in ((1, ""), (3, "stress_")):
            reference = [
                reference_path(x[cut : cut + WINDOW, col], history[-1, col, 3], lag)
                for col in cols
            ]
            for name in reference[0]:
                key = (
                    prefix + name
                    if name in ("entry", "exit", "in_price", "out_price", "net", "why")
                    else name
                )
                expected_array = np.array([v[name] for v in reference])
                values = rows[key][use]
                if name in ("net", "change24"):
                    np.testing.assert_allclose(
                        values, expected_array, atol=1e-14, rtol=1e-14, equal_nan=True
                    )
                else:
                    np.testing.assert_array_equal(values, expected_array)
            count += len(reference)
    if len(rows["tick"]) != liquid:
        raise AssertionError("unmatched inputs")
    return {
        "week": monday(w),
        "liquid": liquid,
        "paths": count,
        "feature_rows": sampled,
        "feature_checks": checks,
        "max_feature_error": maximum,
    }


def verify_paths(raw, panel, dest, first, stop):
    if not (-16 <= first < stop <= 100):
        raise ValueError("invalid audit dates")
    archive = Archive(raw)
    weekly = []
    for w in range(first, stop):
        ids, x = archive.window(w)
        rows = load_week(panel, w)
        np.testing.assert_array_equal(archive.names, rows["names"])
        prices = mark_data(panel, w)
        np.testing.assert_array_equal(prices["ids"], ids)
        np.testing.assert_array_equal(prices["marks"], x[WEEK : 2 * WEEK, :, 3])
        weekly.append(audit_week(w, rows, ids, x))
        del x, prices, rows
        print(weekly[-1], flush=True)
        report = {
            "first": first,
            "stop": stop,
            "complete": w + 1 == stop,
            "maximum": max(r["max_feature_error"] for r in weekly),
            "weekly": weekly,
            **{
                k: sum(d[k] for d in weekly)
                for k in ("paths", "feature_rows", "feature_checks", "liquid")
            },
        }
        dest.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8"
        )


def rank(w, rows, pred, name):
    candidate = np.flatnonzero(rows["eligible"])
    positions = {int(idx): j for j, idx in enumerate(candidate)}
    schedules = {}
    for t in range(0, 2016, 48):
        now = rows["tick"] == t
        universe = rows["late"] if name == "after" else rows["eligible"]
        choices = np.flatnonzero(now & universe).tolist()
        if name == "after":
            choices.sort(key=lambda k: (-rows["features"][k, 2], rows["asset"][k]))
        elif name == "lottery":
            rng = np.random.default_rng([617, w, t])
            choices = rng.permutation(choices).tolist()
        else:
            choices.sort(key=lambda k: pred["rank"][positions[k]])
            if name != "ungated":
                choices = [k for k in choices if pred["approved"][positions[k]]]
        if choices:
            schedules[t] = choices
    return schedules


def _books(root, models, first, stop, account):
    for w in range(first, stop):
        panel = load_week(root, w)
        arm = account if account in ARMS else "full"
        pred = load_predictions(models, w, inputs(panel), arm)
        yield w, panel, mark_data(root, w), rank(w, panel, pred, account)


def verify_cash(root: Path, models: Path, out: Path):
    data = json.loads((out / "summary.json").read_text(encoding="utf8"))
    curves = read_npz(out / "equity.npz")
    first, stop = data["first"], data["stop"]
    with (out / "weeks.csv").open(encoding="utf8", newline="") as f:
        weeks = list(csv.DictReader(f))
    report = {}
    for name, original in data["accounts"].items():
        actual = audit(_books(root, models, first, stop, name), first, stop, name)
        np.testing.assert_allclose(actual["curve"], curves[name], atol=1e-8, rtol=0)
        for key in (
            "trades",
            "wins",
            "signals",
            "mean_exposure",
            "target_weeks",
            "fixed_target_weeks",
            "peak_slots",
            "fees",
            "impact",
            "gross",
            "min_cash",
            "stale_marks",
        ):
            if not isclose(
                actual[key],
                original["winning_trades" if key == "wins" else key],
                abs_tol=1e-8,
                rel_tol=0.0,
            ):
                raise AssertionError((name, key, actual[key], original))
        for expected, observed in zip(
            (r for r in weeks if r["policy"] == name), actual["weekly"], strict=True
        ):
            for k, v in observed.items():
                reference = expected[k]
                if reference in ("True", "False"):
                    reference = int(reference == "True")
                if not isclose(float(reference), v, abs_tol=1e-8, rel_tol=0.0):
                    raise AssertionError((name, expected["week"], k, reference, v))
        report[name] = {
            "marks": len(curves[name]),
            "weeks": stop - first,
            "trades": actual["trades"],
            "max_error": float(np.max(np.abs(actual["curve"] - curves[name]))),
        }
        print(name, report[name], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("paths")
    for item in ("raw", "panel", "output"):
        p.add_argument(item, type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    c = commands.add_parser("cash")
    for item in ("panel", "models", "out"):
        c.add_argument(item, type=Path)
    args = parser.parse_args()
    if args.command == "paths":
        verify_paths(args.raw, args.panel, args.output, args.first, args.stop)
    else:
        report = verify_cash(args.panel, args.models, args.out)
        (args.out / "cash_check.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8"
        )
