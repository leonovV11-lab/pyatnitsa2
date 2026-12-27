"""Second stage fitted exclusively to past out-of-sample V8 predictions.

Scores are expected outcomes per attempted reservation. An unfilled ticket
is zero. This is distinct from the probability of a win given a fill.
"""

from __future__ import annotations

import numpy as np

from research_launch_model import groups
from research_launch_panel import COLUMNS, STEP
from research_launch_paths import STOP
from research_launch_position import COINS, NAMES

LABELS = ("net", "positive", "filled", "early", "stop")
FEATURES = (
    "vol24h",
    "log_turnover",
    "high_gap",
    "residual_1h",
    "residual_4h",
    "beta",
    "compression",
    "flow_1h",
    "flow_change",
)
COMMON = ("r1h", "r4h", "vol24h", "flow_1h", "compression")
ARMS = ("full", "without_position", "portable", "spot")
POLICIES = (*ARMS, "percent", "ungated", "stress")


def history(w: int):
    if not 0 <= w <= 103:
        raise ValueError("unregistered interval")
    return range(max(-5, w - 27), w - 1)


def schema(interest: bool):
    local = [
        "early",
        "positive",
        "net",
        "percentile",
        "first_two",
        "positive_part",
        *FEATURES,
    ]
    market = [
        "mean_early",
        "mean_positive",
        "mean_net",
        "sd_early",
        "sd_positive",
        "sd_net",
        *("median_" + k for k in COMMON),
        "breadth",
        "leader_mean",
        "positive_share",
    ]
    if interest:
        market.extend(s + "." + k for s in COINS for k in NAMES)
        local.extend(("beta_oi4h", "vol_oi24h", "flow_aggressive", "beta_crowding"))
    return {"local": local, "market": market}


def design(obs, heads, position):
    """A slice may use the same moment for peer statistics, never later rows."""
    ticks = obs["tick"]
    if (
        heads.shape != (len(ticks), 4)
        or not np.isfinite(heads).all()
        or not ((heads[:, :2] >= 0) & (heads[:, :2] <= 1)).all()
        or not len(ticks)
        or np.any(ticks < 0)
        or np.any(ticks % STEP)
        or ticks.max() >= 42 * STEP
    ):
        raise ValueError("invalid out-of-sample forecast")
    f = obs["features"]
    if f.shape != (len(ticks), len(COLUMNS)) or not np.isfinite(f).all():
        raise ValueError("bad spot features")
    if position is not None and (
        position.ndim != 2
        or position.shape[1] != 12
        or np.isinf(position).any()
        or ticks.max() // STEP >= len(position)
    ):
        raise ValueError("misaligned positioning")
    use = position is not None
    local = np.empty((len(ticks), len(schema(use)["local"])))
    x = f[:, [COLUMNS.index(k) for k in FEATURES]]
    macro = f[:, [COLUMNS.index(k) for k in COMMON]]
    common = []
    weights = np.empty(len(ticks))
    key = np.empty(len(ticks), int)
    for j, r in enumerate(groups(ticks)):
        p = heads[r, :3]
        n = len(p)
        order = np.lexsort((obs["asset"][r], -p[:, 2]))
        ranking = np.empty(n, int)
        ranking[order] = np.arange(n)
        between = [
            *p.mean(0),
            *p.std(0),
            *np.median(macro[r], 0),
            np.mean(macro[r, 1] > 0),
            p[order[:2], 2].mean(),
            np.mean(p[:, 2] > 0),
        ]
        within = [p, ranking / max(n - 1, 1), ranking < 2, np.maximum(0, p[:, 2]), x[r]]
        if position is not None:
            z = position[int(ticks[r.start]) // STEP]
            between.extend(z)
            # Missing inputs stay missing. No substitution of one asset for the other.
            oi4, oi24, _, _, crowd, flow = z.reshape(2, 6).mean(axis=0)
            beta = f[r, COLUMNS.index("beta")]
            within.extend(
                (
                    beta * oi4,
                    f[r, COLUMNS.index("vol24h")] * oi24,
                    f[r, COLUMNS.index("flow_1h")] * flow,
                    beta * (crowd - 0.5),
                )
            )
        a = np.column_stack(within)
        local[r] = a - a.mean(0)
        weights[r] = 1.0 / n
        key[r] = j
        common.append(between)
    return {"market": np.asarray(common), "local": local, "weight": weights, "key": key}


def targets(rows):
    """Training only. Keep actual stop overshoots, writeoffs and positive tails."""
    sel = rows["eligible"]
    net = rows["net"][sel]
    filled = rows["entry"][sel] >= 0
    stop = rows["why"][sel] == STOP
    if (
        not np.isfinite(net).all()
        or np.any(net < -1)
        or np.any(net[~filled] != 0)
        or np.any(stop & ~filled)
    ):
        raise ValueError("inconsistent historical outcomes")
    return np.column_stack((net, net > 0, filled, rows["early"][sel], stop))


def weighted_ridge(x, y, weight, t):
    """Use training-only means and variances, equally weighted timestamps."""
    if (
        not len(x)
        or x.ndim != 2
        or y.ndim != 2
        or t.ndim != 2
        or t.shape[1] != x.shape[1]
        or len(y) != len(x)
        or weight.shape != (len(x),)
        or not np.isfinite(weight).all()
        or (weight <= 0).any()
        or np.isinf(x).any()
        or np.isinf(t).any()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid training sample or weights")
    # Keeping only variable missingness indicators is equivalent to dropping
    # zero-variance columns after adding all indicators.
    mask = np.isnan(x).any(0)
    x = np.column_stack((x, np.isnan(x[:, mask])))
    t = np.column_stack((t, np.isnan(t[:, mask])))
    w = weight / weight.sum()
    missing = np.isnan(x)
    x[missing] = 0.0
    mean = (w @ x) / np.maximum(1.0 - w @ missing, 1e-12)
    x -= mean
    x[missing] = 0.0
    scale = np.sqrt(w @ (x * x))
    active = scale > 1e-10
    intercept = w @ y
    if not active.any():
        return np.broadcast_to(intercept, (len(t), len(intercept))).copy()
    train = np.clip(x[:, active] / scale[active], -5.0, 5.0)
    z = t[:, active]
    test = np.clip(
        np.where(np.isnan(z), 0.0, (z - mean[active]) / scale[active]), -5.0, 5.0
    )
    avg = w @ train
    train -= avg
    gram = train.T * w
    beta = np.linalg.solve(
        gram @ train + np.eye(train.shape[1]), gram @ (y - intercept)
    )
    return intercept + (test - avg) @ beta


def fit(w, prior, current):
    if set(prior) != set(history(w)):
        raise ValueError("wrong training dates or missing embargo")
    market_x, market_y, local_x, local_y, weight = [], [], [], [], []
    for k in history(w):
        d, y = prior[k]
        if y.shape != (len(d["key"]), len(LABELS)):
            raise ValueError("bad label shape")
        local_y.append(y.copy())
        for ix in groups(d["key"]):
            avg = y[ix].mean(0)
            market_y.append(avg)
            local_y[-1][ix] -= avg
        market_x.append(d["market"])
        local_x.append(d["local"])
        weight.append(d["weight"])
    base = weighted_ridge(
        np.concatenate(market_x),
        np.asarray(market_y),
        np.ones(len(market_y)),
        current["market"],
    )
    dev = weighted_ridge(
        np.concatenate(local_x),
        np.concatenate(local_y),
        np.concatenate(weight),
        current["local"],
    )
    for ix in groups(current["key"]):
        dev[ix] -= dev[ix].mean(0)
    combined = base[current["key"]] + dev
    if not np.isfinite(combined).all():
        raise ValueError("invalid second stage")
    combined[:, 1:] = np.clip(combined[:, 1:], 0.0, 1.0)
    out = {k: combined[:, i] for i, k in enumerate(LABELS)}
    for k in ("positive", "stop"):
        out[k] = np.minimum(out[k], out["filled"])
    out["net"] = np.where(
        out["filled"] > 0, np.maximum(-out["filled"], out["net"]), 0.0
    )
    out["positive_if_filled"] = np.divide(
        out["positive"],
        out["filled"],
        out=np.full(len(dev), np.nan),
        where=out["filled"] > 0,
    )
    out["market_net"] = base[current["key"], 0]
    return out


def rank_cash(obs, net, policy):
    """Rank using only information available before reservation."""
    t = obs["tick"]
    asset = obs["asset"]
    volume = obs["turnover"]
    if (
        policy not in POLICIES
        or net.shape != t.shape
        or volume.shape != t.shape
        or asset.shape != t.shape
        or np.any(volume <= 0)
        or not np.isfinite(net + volume).all()
    ):
        raise ValueError("invalid ticket inputs")
    cash = np.minimum(100.0, 0.001 * volume) * net
    score = net if policy == "percent" else cash
    rank = np.empty(len(t), int)
    for part in groups(t):
        order = np.lexsort((asset[part], -score[part]))
        rank[part.start + order] = np.arange(1, len(order) + 1)
    return {
        "rank": rank,
        "cash": cash,
        "approved": np.ones(len(t), bool) if policy == "ungated" else cash > 0,
    }
