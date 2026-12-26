"""Diagnostics for frozen, historical signals. None of these results feed selection."""

from __future__ import annotations

from itertools import groupby

import numpy as np
import pandas as pd

from research_pressure_book import CAPITAL, Book, drawdown


def max_run(values):
    return max((sum(1 for _ in g) for v, g in groupby(values) if v), default=0)


def calibration(prob, realized) -> list[dict]:
    p, y = np.asarray(prob, dtype=float), np.asarray(realized, dtype=float)
    if (
        p.shape != y.shape
        or not (np.isfinite(p) & (p >= 0) & (p <= 1) & np.isin(y, [0, 1])).all()
    ):
        raise ValueError("invalid probability or binary target")
    bins = np.minimum((p * 10).astype(int), 9)
    return [
        {
            "from": i / 10,
            "n": int((bins == i).sum()),
            "predicted": float(p[bins == i].mean()),
            "observed": float(y[bins == i].mean()),
        }
        for i in range(10)
        if (bins == i).any()
    ]


def probability(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return {
        "n": len(p),
        "predicted": float(p.mean()),
        "observed": float(y.mean()),
        "brier": float(np.mean((y - p) ** 2)),
        "constant_half": float(np.mean((y - 0.5) ** 2)),
        "bins": calibration(p, y),
    }


def quality(sample: pd.DataFrame) -> dict:
    p = sample.dropna(subset=["p_up", "actual6h"])
    x = sample.dropna(subset=["p_win", "net"])
    price = None
    trade = None
    if len(p):
        y = p.actual6h
        price = {
            **probability(p.p_up, y > 0),
            "mean_return": float(y.mean()),
            "interval_coverage": float(((y >= p.q10) & (y <= p.q90)).mean()),
            "width": float((p.q90 - p.q10).mean()),
            "median_absolute_error": float((y - p.q50).abs().median()),
        }
    if len(x):
        wins = x.net > 0
        trade = {
            **probability(x.p_win, wins),
            "mean_predicted": float(x["mean"].mean()),
            "mean_observed": float(x.net.mean()),
            "mean_win": float(x.net[wins].mean()) if wins.any() else None,
            "mean_nonwin": float(x.net[~wins].mean()) if (~wins).any() else None,
        }
        for field in ("stop", "tp1", "tp2"):
            trade[field] = {
                "predicted": float(x["p_" + field].mean()),
                "observed": float(x[field].mean()),
            }
    return {"price": price, "trade": trade, "rows": len(sample)}


def rank_diagnostic(frame: pd.DataFrame) -> dict:
    """Pair only simultaneous alternatives with known labels. Never choose a trade from this."""
    available = frame.dropna(subset=["actual6h", "p_up"])
    ordered = available.sort_values(
        ["stamp", "p_up", "asset"], ascending=[True, False, True]
    )
    grouped = ordered.groupby("stamp")
    by_time = grouped["actual6h"].agg(["first", "last", "mean", "size"])
    clocks = by_time[by_time["size"] >= 2]
    if not len(clocks):
        return {"clocks": 0}
    return {
        "clocks": len(clocks),
        "top": float(clocks["first"].mean()),
        "minus_bottom": float((clocks["first"] - clocks["last"]).mean()),
        "minus_basket": float((clocks["first"] - clocks["mean"]).mean()),
    }


def summarize(book: Book) -> dict:
    if not book.weeks:
        raise ValueError("cannot mix partial observations with full weeks")
    r = np.asarray([w["return_pct"] for w in book.weeks])
    pnls = np.asarray([t["pnl"] for t in book.trades], float)
    completed = [t for t in book.trades if t["exit_at"] is not None]
    profit = np.asarray([t["pnl"] for t in completed], float)
    idle = [w["entries"] == 0 for w in book.weeks]
    wins = int(np.sum([w["hit"] for w in book.weeks]))
    gross = sum(t["gross"] for t in book.trades)
    fees = sum(t["fees"] for t in book.trades)
    impact = sum(t["impact"] for t in book.trades)
    pnl = float(book.nav[-1] - CAPITAL)
    if abs(gross - fees - impact - pnl) > 1e-6:
        raise ArithmeticError("unattributed costs")
    return {
        "mode": book.mode.name,
        "weeks": len(r),
        "wins_5pct": wins,
        "all_weeks_pass": wins == len(r),
        "positive_weeks": int((r > 0).sum()),
        "negative_weeks": int((r < 0).sum()),
        "zero_weeks": int((r == 0).sum()),
        "no_new_positions": sum(idle),
        "idle_run": max_run(idle),
        "median_week_pct": float(np.median(r)),
        "best_week_pct": float(r.max()),
        "worst_week_pct": float(r.min()),
        "start_nav": CAPITAL,
        "end_nav": float(book.nav[-1]),
        "return_pct": 100 * pnl / CAPITAL,
        "drawdown_pct": drawdown(book.nav),
        "spent_pct": float(book.used.mean() * 100),
        "peak_spent_pct": float(book.used.max() * 100),
        "peak_overlap": int(book.slots.max()),
        "trades": len(book.trades),
        "closed": len(completed),
        "assets": len({t["asset"] for t in completed}),
        "winning_trades": int((profit > 0).sum()),
        "win_rate": float((profit > 0).mean()) if len(profit) else None,
        "gross": gross,
        "fees": fees,
        "impact": impact,
        "pnl": pnl,
        "minus_largest_contribution": float(pnl - pnls.max()) if len(pnls) else None,
        "states": dict(book.states),
        "attempts": len(book.attempts),
    }


def price_slice(frame: pd.DataFrame) -> dict:
    return {"quality": quality(frame), "rank": rank_diagnostic(frame)}


def study_diagnostics(
    predictions: pd.DataFrame, labels: pd.DataFrame, selected: dict[str, set[tuple]]
) -> dict:
    df = predictions.join(labels.drop(columns=["asset", "stamp"]))
    if not predictions[["asset", "stamp"]].equals(labels[["asset", "stamp"]]):
        raise ValueError("label identity mismatch")
    candidates = pd.DataFrame(df.loc[df.eligible])
    out = {
        "all": price_slice(df),
        "setups": price_slice(candidates),
        "admitted": price_slice(pd.DataFrame(df.loc[df.admitted])),
        "risk_event": price_slice(pd.DataFrame(df.loc[df.event_risk])),
        "assets": {str(k): quality(g) for k, g in df.groupby("asset")},
    }
    for mode, keys in selected.items():
        index = pd.MultiIndex.from_arrays([candidates.stamp, candidates.asset])
        matches = candidates[index.isin(list(keys))] if keys else candidates.iloc[:0]
        if len(matches) != len(keys):
            raise ValueError("unmatched terminal label")
        out[mode] = price_slice(pd.DataFrame(matches))
    return out
