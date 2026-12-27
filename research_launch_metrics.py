"""Out-of-sample forecast metrics. Counts include failed entries and early moves.
Do not confuse a 24-hour mark, a correctly anticipated event and an executed PnL.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from research_launch_model import groups
from research_launch_panel import WEEK


def div(a, b):
    return float(a / b) if b else None


def by_probability(rows, pred):
    mask = np.zeros(len(rows["tick"]), bool)
    for ix in groups(rows["tick"]):
        order = np.lexsort((rows["asset"][ix], -pred["p_early"][ix]))
        mask[ix.start + order[:2]] = True
    return mask


def separate(rows, mask, week, last):
    keep = np.zeros_like(mask)
    for i in np.flatnonzero(mask):
        key = int(rows["asset"][i])
        at = week * WEEK + int(rows["tick"][i])
        if at - last.get(key, at - 288) >= 288:
            last[key] = at
            keep[i] = True
    return keep


def paired(left, right):
    """Descriptive 95% interval over matched, circular two-week blocks.

    No individual coin, overlapping forecast or minute is treated as an
    independent repetition. This is not a confidence bound for future returns.
    """
    a, b = np.asarray(left, float), np.asarray(right, float)
    if a.ndim != 1 or not len(a) or a.shape != b.shape or not np.isfinite(a - b).all():
        raise ValueError("Unpaired or non-finite series")
    n = len(a)
    rng = np.random.default_rng(20261226)
    starts = rng.integers(n, size=(4000, (n + 1) // 2))
    indices = np.stack([starts, (starts + 1) % n], axis=2).reshape(4000, -1)[:, :n]
    diff = a - b
    lo, hi = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
    return {
        "difference": float(diff.mean()),
        "low": float(lo),
        "high": float(hi),
        "weeks": n,
    }


class Score:
    def __init__(self):
        self.n: defaultdict[str, float] = defaultdict(int)
        self.lead = []
        self.bins = {k: np.zeros((3, 10)) for k in ("early", "positive")}

    def add(self, obs, pred, mask, prior):
        if not np.any(mask):
            return
        early = obs["early"][mask]
        net = obs["net"][mask]
        win = net > 0
        launch = pred["p_early"][mask]
        q = pred["p_positive"][mask]
        if (
            np.any((launch < 0) | (launch > 1) | (q < 0) | (q > 1))
            or not np.isfinite(launch + q + net).all()
        ):
            raise ValueError("non-finite outcome or invalid probability")
        x = obs["change24"][mask]
        valid = np.isfinite(x)
        rose = x > 0
        inside = (x >= pred["q10"][mask]) & (x <= pred["q90"][mask])
        self.lead.extend(obs["lead"][mask][early].tolist())
        counts = {
            "n": len(net),
            "filled": int((obs["entry"][mask] > 0).sum()),
            "early": int(early.sum()),
            "too_soon": int(obs["too_soon"][mask].sum()),
            "positive": int(win.sum()),
            "gross_positive": int(
                (obs["out_price"][mask] > obs["in_price"][mask]).sum()
            ),
            "net": float(net.sum()),
            "predicted": float(pred["adjusted"][mask].sum()),
            "up_count": int(rose[valid].sum()),
            "mature": int(valid.sum()),
            "inside": int(inside[valid].sum()),
            "prob_up": float(pred["p_up"][mask][valid].sum()),
            "width": float((pred["q90"][mask] - pred["q10"][mask])[valid].sum()),
            "brier_up": float(np.sum((pred["p_up"][mask][valid] - rose[valid]) ** 2)),
        }
        for key, amount in counts.items():
            self.n[key] += amount
        for k, p, y, base in (
            ("early", launch, early, prior[0]),
            ("positive", q, win, prior[1]),
        ):
            self.n["p_" + k] += float(p.sum())
            self.n["brier_" + k] += float(np.sum((p - y) ** 2))
            self.n["constant_" + k] += float(np.sum((np.full(len(y), base) - y) ** 2))
            bucket = np.minimum(9, np.floor(p * 10).astype(int))
            self.bins[k] += np.stack(
                [np.bincount(bucket, weights=w, minlength=10) for w in (None, p, y)]
            )

    def report(self):
        c = self.n
        result: dict[str, Any] = {
            k: int(c[k])
            for k in (
                "n",
                "filled",
                "positive",
                "gross_positive",
                "early",
                "too_soon",
                "up_count",
                "mature",
            )
        }
        for k in ("early", "positive"):
            bins = self.bins[k].T
            result.update(
                {
                    k + "_rate": div(c[k], c["n"]),
                    "forecast_" + k: div(c["p_" + k], c["n"]),
                    "brier_" + k: div(c["brier_" + k], c["n"]),
                    "prior_brier_" + k: div(c["constant_" + k], c["n"]),
                    "calibration_gap_" + k: div(
                        float(np.abs(bins[:, 1] - bins[:, 2]).sum()), c["n"]
                    ),
                    "bins_" + k: [
                        {
                            "from": i / 10,
                            "n": int(n),
                            "probability": div(score, n),
                            "actual": div(y, n),
                        }
                        for i, (n, score, y) in enumerate(bins)
                        if n
                    ],
                }
            )
        result.update(
            {
                "median_lead_min": float(np.median(self.lead)) if self.lead else None,
                "net_win_if_filled": div(c["positive"], c["filled"]),
                "mean_net": div(c["net"], c["n"]),
                "mean_forecast": div(c["predicted"], c["n"]),
                "up_rate": div(c["up_count"], c["mature"]),
                "forecast_up": div(c["prob_up"], c["mature"]),
                "interval_coverage": div(c["inside"], c["mature"]),
                "interval_mean_width": div(c["width"], c["mature"]),
                "brier_up": div(c["brier_up"], c["mature"]),
            }
        )
        return result
