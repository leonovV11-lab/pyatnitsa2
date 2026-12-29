"""Frozen post-selection adjustment, applied only after V15 scoring.

The calibration input consists of the first two positive pre-allocation
proposals at each historical decision, including those that could not be
bought. Historical missed fills have zero outcome. No self-financing or
performance claims are made for this diagnostic sample.
"""

from __future__ import annotations

import numpy as np

from research_launch_clock import CLOCK
from research_launch_horizon_study import rank
from research_launch_panel import STEP
from research_launch_payoff import combine

PORTFOLIOS = ("regime", "pooled", "leaders", "frequent")
SPANS = ((52, 100), (100, 103), (-105, -93))


def available(w: int):
    """Skip the immediately preceding week, with separate H and A-C histories."""
    if 52 <= w < 103:
        return range(w - 27, w - 1)
    if -105 <= w < -93:
        return range(-113, w - 1)
    raise ValueError("unregistered calibration period")


def leaders(x, c, p):
    """Contemporaneous data only. spot column 1 is liquid median four-hour return."""
    n = len(x["tick"])
    if (
        int(x["week"]) != int(c["week"])
        or p.shape != (n, 6)
        or not np.isin(x["tick"], CLOCK).all()
        or np.any(x["turnover"] <= 0)
    ):
        raise ValueError("invalid cross section")
    np.testing.assert_allclose(combine(p[:, :4]), p, rtol=0, atol=1e-13)
    v = c["spot"][x["tick"] // STEP, 1]
    if not np.isfinite(v).all():
        raise ValueError("missing contemporaneous state")
    _, pos, _, approved = rank(x, p[:, 5], False)
    b = np.minimum(100.0, 0.001 * x["turnover"])
    win = p[:, 0] * p[:, 1] * p[:, 2]
    loss = p[:, 0] * (1 - p[:, 1]) * p[:, 3]
    np.testing.assert_allclose(win - loss, p[:, 5], rtol=1e-12, atol=1e-12)
    return {
        "top": (pos <= 2) & approved,
        "up": v > 0,
        "median": v,
        "budget": b,
        "gain": win,
        "loss": loss,
        "score": p[:, 5].copy(),
        "rank": pos,
    }


def realized(a, y):
    """Store both sides in USDT on the model budget, independent of allocations."""
    if (
        y.shape != a["budget"].shape
        or not np.isfinite(y).all()
        or np.any(y < -1.0 - 1e-12)
    ):
        raise ValueError("invalid normalized outcome")

    def group(mask):
        b = a["budget"][mask]
        net = b * y[mask]
        return [
            len(b),
            b @ a["gain"][mask],
            b @ a["loss"][mask],
            np.maximum(net, 0.0).sum(),
            np.maximum(-net, 0.0).sum(),
        ]

    return np.array([group(a["top"] & (a["up"] == u)) for u in (False, True)], float)


def factors(history, w):
    span = available(w)
    if set(span) != set(history) or not 7 <= len(span) <= 26:
        raise ValueError("history mismatch or embargo violation")
    obs = np.array([history[i] for i in span])
    if obs.shape != (len(span), 2, 5) or not np.isfinite(obs).all() or np.any(obs < 0):
        raise ValueError("invalid historical contributions")

    def scales(v):
        n, g, l, won, lost = v
        valid = bool(n > 0 and g > 0 and l > 0)
        return {
            "n": int(n),
            "predicted_gain": float(g),
            "predicted_loss": float(l),
            "actual_gain": float(won),
            "actual_loss": float(lost),
            "valid": valid,
            "gain": float(won / g) if valid else 0.0,
            "loss": float(lost / l) if valid else 0.0,
        }

    sums = obs.sum(axis=0)
    return {
        "up": scales(sums[1]),
        "down": scales(sums[0]),
        "pooled": scales(sums.sum(0)),
    }


def apply(a, k, policy):
    if policy == "frequent":
        return a["score"].copy()
    if policy == "leaders":
        return np.where(a["top"], a["score"], 0.0)
    if policy not in ("regime", "pooled"):
        raise ValueError("unknown comparison")
    out = np.zeros_like(a["score"])
    for state, u in (("up", True), ("down", False)):
        j = a["top"] & (a["up"] == u)
        f = k[state if policy == "regime" else "pooled"]
        if f["valid"]:
            out[j] = a["gain"][j] * f["gain"] - a["loss"][j] * f["loss"]
    return out


def decisions(x, a, k):
    """An excluded leader can never be replaced by a lower-ranked pair."""
    res = {key: rank(x, apply(a, k, key), False) for key in PORTFOLIOS}
    for key in PORTFOLIOS[:3]:
        if np.any(res[key][3] & ~a["top"]) or any(
            len(v) > 2 for v in res[key][0].values()
        ):
            raise ValueError("backfilled outside leader set")
    return res
