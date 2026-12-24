"""Post-horizon diagnostics, with explicit missing labels and week-level uncertainty."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from research_forecast_model import FACTOR, Model, finite


def hac(values: list[float]) -> dict:
    """Approximate 95% interval, Bartlett weights, three lags, no independence of assets assumed."""
    n = len(values)
    if n < 4:
        return {"mean": math.fsum(values) / n if n else None, "lo": None, "hi": None}
    mean = math.fsum(values) / n
    r = np.asarray(values) - mean
    long = float(
        r @ r + sum(2 * (1 - lag / 4) * (r[lag:] @ r[:-lag]) for lag in (1, 2, 3))
    )
    half = 1.96 * math.sqrt(max(long, 0.0)) / n
    return {"mean": mean, "lo": mean - half, "hi": mean + half}


def interval_loss(lo: float, hi: float, x: float) -> float:
    return hi - lo + 10 * max(lo - x, 0.0, x - hi)


def naive(model: Model) -> dict:
    q = model.naive
    lo, mid, hi = np.quantile(q, [0.1, 0.5, 0.9])
    return {
        "p_up": float(np.mean(q > 0)),
        "p_net": float(np.mean((1 + q) * FACTOR > 1)),
        "low": float(lo),
        "median": float(mid),
        "high": float(hi),
    }


def evaluate(r: dict, entry: float, exit_price: float, baseline: dict) -> dict:
    """The net probability refers to standard proportional costs, not order size constraints."""
    out: dict = dict(r, entry_quote=finite(entry), exit_quote=finite(exit_price))
    if r["p_up"] is None:
        return dict(out, outcome="unavailable")
    if not math.isfinite(entry):
        return dict(out, outcome="missing_entry")
    if not math.isfinite(exit_price):
        return dict(out, outcome="missing_exit")
    if min(entry, exit_price) <= 0:
        raise ValueError("Inconsistent quote")
    change = float(exit_price / entry - 1)
    direction = "up" if change > 0 else "down" if change < 0 else "flat"
    out.update(
        outcome="scored",
        actual=change,
        actual_direction=direction,
        correct=direction == r["direction"],
        model_net=(1 + change) * FACTOR - 1,
    )
    growth = int(change > 0)
    for prefix, row in (("", r), ("naive_", baseline)):
        p = row["p_up"]
        if (
            not 0 <= p <= 1
            or not 0 <= row["p_net"] <= 1
            or not row["low"] <= row["median"] <= row["high"]
        ):
            raise ValueError("Inconsistent distribution")
        out[prefix + "brier"] = (p - growth) ** 2
        out[prefix + "brier_net"] = (row["p_net"] - int(out["model_net"] > 0)) ** 2
        out[prefix + "log_loss"] = -math.log(max(1.0e-12, p if growth else 1 - p))
        out[prefix + "absolute_error"] = abs(change - row["median"])
        out[prefix + "in_range"] = row["low"] <= change <= row["high"]
        out[prefix + "interval_loss"] = interval_loss(row["low"], row["high"], change)
        out[prefix + "width"] = row["high"] - row["low"]
    return out


def quality(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["outcome"] == "scored"]
    issued = sum(r["outcome"] != "unavailable" for r in rows)
    stamp = defaultdict(list)
    bins = defaultdict(list)
    for r in valid:
        stamp[r["stamp"]].append(r["brier"] - r["naive_brier"])
        bins[min(9, int(r["p_up"] * 10))].append(r)
    group = {
        "rows": len(rows),
        "issued": issued,
        "scored": len(valid),
        "weeks": len(stamp),
        "missing_entry": sum(r["outcome"] == "missing_entry" for r in rows),
        "missing_exit": sum(r["outcome"] == "missing_exit" for r in rows),
    }
    if len(valid) + group["missing_entry"] + group["missing_exit"] != issued:
        raise ValueError("Incomplete scoring")
    out: dict = dict(group)
    for field in [
        "correct",
        "actual",
        "p_up",
        "p_net",
        *(
            p + k
            for p in ("", "naive_")
            for k in (
                "brier",
                "brier_net",
                "log_loss",
                "absolute_error",
                "in_range",
                "width",
                "interval_loss",
            )
        ),
    ]:
        out[field] = math.fsum(r[field] for r in valid) / len(valid) if valid else None
    out["up_fraction"] = (
        sum(r["actual"] > 0 for r in valid) / len(valid) if valid else None
    )
    out["profitable_fraction"] = (
        sum(r["model_net"] > 0 for r in valid) / len(valid) if valid else None
    )
    out["brier_skill"] = (
        1 - out["brier"] / out["naive_brier"] if out["naive_brier"] else None
    )
    out["weekly_delta"] = hac([math.fsum(a) / len(a) for t, a in sorted(stamp.items())])
    out["bins"] = [
        {
            "start": k / 10,
            "n": len(z),
            "expected": math.fsum(r["p_up"] for r in z) / len(z),
            "actual": sum(r["actual"] > 0 for r in z) / len(z),
        }
        for k, z in sorted(bins.items())
    ]
    out["calibration_gap"] = (
        math.fsum(abs(b["actual"] - b["expected"]) * b["n"] for b in out["bins"])
        / len(valid)
        if valid
        else None
    )
    return out
