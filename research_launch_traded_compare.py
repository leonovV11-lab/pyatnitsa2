"""Reconcile daily exchange archives with the direct OKX 5m delivery (offline)."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_input import _root, _save
from research_launch_impulse_study import days_recent
from research_launch_okx_source import active
from research_launch_universe_data import ACTIVE, day, label, read_json, read_seal


def align(assets, parts):
    """Take the last 19 hours and the following five hours of UTC+8 days."""
    require(len(set(assets)) == len(assets), "ambiguous assets")
    out = []
    for (names, bars), s in zip(parts, [slice(60, 288), slice(60)], strict=True):
        require(len(set(names)) == len(names), "duplicate name")
        require(
            bars.ndim == 3 and bars.shape[:2] == (288, len(names)), "wrong source shape"
        )
        lookup = {k: i for i, k in enumerate(names)}
        y = bars[s]
        block = np.full((len(y), len(assets), bars.shape[-1]), np.nan)
        for col, asset in enumerate(assets):
            if asset in lookup:
                block[:, col] = y[:, lookup[asset]]
        out.append(block)
    return np.concatenate(out)


def differences(left, right):
    source, stored = (np.isfinite(q).all(axis=2) for q in [left, right])
    both = source & stored
    prices = (left[:, :, :4] != right[:, :, :4]).any(axis=2) & both
    volumes = (~np.isclose(left[:, :, 4:], right[:, :, 4:], atol=1e-8, rtol=1e-12)).any(
        axis=2
    ) & both
    return source, stored, both, prices, volumes


def summarize(left, right):
    source, stored, both, prices, volumes = differences(left, right)
    return dict(
        common=int(both.sum()),
        ohlc_changed=int(prices.sum()),
        **{
            k + "_changed": int(((left[:, :, i] != right[:, :, i]) & both).sum())
            for i, k in enumerate(("open", "high", "low", "close"))
        },
        volume_changed=int(volumes.sum()),
        missing_in_zip=int((source & ~stored).sum()),
        missing_in_api=int((~source & stored).sum()),
        absent_both=int((~source & ~stored).sum()),
        exact_rows=int(((left == right).all(axis=2) & both).sum()),
    )


def compare(legacy, fixed, rest):
    require(legacy.shape == fixed.shape == rest.shape, "calendar size")
    require(
        np.array_equal(np.isfinite(legacy), np.isfinite(fixed))
        and np.array_equal(legacy[:, :, 4:], fixed[:, :, 4:], equal_nan=True),
        "different coverage or volume",
    )
    mask = (legacy[:, :, 4] > 0) & np.isfinite(rest[:, :, 4])
    z, q = legacy[mask], fixed[mask]
    vwap = z[:, 5] / z[:, 4]
    price_changes = np.maximum(z[:, 0], vwap) != np.maximum(q[:, 0], vwap)
    return {
        "before": summarize(rest, legacy),
        "after": summarize(rest, fixed),
        "matched_active": int(mask.sum()),
        "entry_base_float_changed": int(price_changes.sum()),
    }


def next_days(root, info, names, date0):
    parts = []
    for tag in (str(date0), str(date0 + timedelta(days=1))):
        key = label(tag, "next")
        parts.append(day(root, tag, info["sha256"][key], "next"))
    return align(names, parts)


def run(
    legacy: Path,
    fixed: Path,
    direct: Path,
    legacy_sha: str,
    fixed_sha: str,
    direct_sha: str,
    destination: Path,
):
    a = read_seal(legacy, legacy_sha, "next")
    b = read_seal(fixed, fixed_sha, "next")
    require(
        "aggregation" not in a
        and b["aggregation"] == ACTIVE
        and a["previous_sha256"] == b["previous_sha256"]
        and a["names"] == b["names"]
        and a["counts"] == b["counts"],
        "different archives or aggregation",
    )
    public = read_json(_root(direct, "manifest.json"), direct_sha)
    names = tuple(sorted(i.symbol for i in active().values()))
    x = days_recent(direct, public, names)
    rows = {}
    for i in range(9):
        tag = date(2026, 12, 21) + timedelta(days=i)
        rows[str(tag)] = compare(
            next_days(legacy, a, names, tag),
            next_days(fixed, b, names, tag),
            x[288 * i : 288 * (i + 1)],
        )
    total = {}
    for key, obj in next(iter(rows.values())).items():
        if isinstance(obj, dict):
            total[key] = {k: sum(r[key][k] for r in rows.values()) for k in obj}
        else:
            total[key] = sum(r[key] for r in rows.values())
    result = {
        "archive_before": legacy_sha,
        "archive_after": fixed_sha,
        "direct": direct_sha,
        "pairs": len(names),
        "slots": 9 * 288 * len(names),
        "days": rows,
        "totals": total,
    }
    _save(_root(destination.parent, destination.name), result)
    print(total)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "fixed", "direct"):
        p.add_argument(name, type=Path)
    for name in ("legacy_sha", "fixed_sha", "direct_sha"):
        p.add_argument(name)
    p.add_argument("destination", type=Path)
    run(**vars(p.parse_args()))
