"""Post-study diagnostics. Read outputs only. No changes to parameters or portfolio selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pressure_policy import DAY, FEE, IMPACT, Entry, bounds
from research_pressure_data import DATA_START, END, START, Market, market_panel
from research_pressure_execution import Costs
from research_pressure_model import proposal
from research_pressure_study import checksums
from research_pressure_transfer import EXT_END, extend
from research_pressure_verify import verify_clock


def cost_split(trades: pd.DataFrame) -> dict:
    if not np.allclose(
        trades.gross - trades.fees - trades.impact, trades.pnl, rtol=0.0, atol=1e-8
    ):
        raise ValueError("unattributed outcome")
    return {
        "n": len(trades),
        "wins_gross": int((trades.gross > 0).sum()),
        "wins_after_fee_only": int((trades.gross > trades.fees).sum()),
        "wins_net": int((trades.pnl > 0).sum()),
        "flipped": int(((trades.gross > 0) & (trades.pnl <= 0)).sum()),
        **{
            k: float(trades[k].sum())
            for k in ["gross", "fees", "impact", "pnl", "cost"]
        },
    }


def first_revisit(minutes: np.ndarray, idea: Entry) -> int | None:
    """First later minute open inside bounds. Diagnostic only, may be past the alert TTL."""
    lo, hi = bounds(idea, FEE, IMPACT)
    for i, (price, _, low, _, vol, amount) in enumerate(minutes[:6]):
        if min(vol, amount) <= 0:
            continue
        if i >= 2 and price > idea.stop and lo <= price * (1 + IMPACT) <= hi:
            return i
        if low <= idea.stop:
            break
    return None


def sequential_reference(candidates: pd.DataFrame) -> dict:
    # A simple rolling past base rate, using only outcomes from the evaluation
    # period once they have matured. Both models are scored on identical rows.
    known = candidates.dropna(subset=["net", "matured", "p_win"])
    model = []
    base = []
    for date, group in known.groupby("week"):
        past = known.loc[known.matured < int(str(date)) - DAY]
        if not len(past):
            continue
        naive = float((past.net > 0).mean())
        y = (group.net > 0).to_numpy(dtype=float)
        base.extend((naive - y) ** 2)
        model.extend((group.p_win.to_numpy(dtype=float) - y) ** 2)
    return {
        "n": len(model),
        "past_brier": float(np.mean(base)) if base else None,
        "model_brier": float(np.mean(model)) if model else None,
    }


def relative_value(candidates: pd.DataFrame) -> dict:
    ordered = candidates.dropna(subset=["net", "adjusted", "pressure"]).sort_values(
        ["stamp", "adjusted", "pressure", "asset"], ascending=[True, False, False, True]
    )
    basket = ordered.groupby("stamp")["net"].agg(["first", "last", "mean", "size"])
    rows = basket[basket["size"] >= 2]
    if not len(rows):
        return {"clocks": 0}
    return {
        "clocks": len(rows),
        "best_minus_worst": float((rows["first"] - rows["last"]).mean()),
        "best_minus_all": float((rows["first"] - rows["mean"]).mean()),
        "first": float(rows["first"].mean()),
        "last": float(rows["last"].mean()),
    }


def diagnostic(root: Path, markets: dict[str, Market]) -> dict:
    if checksums(root) != json.loads(
        (root / "hashes.json").read_text(encoding="utf-8")
    ):
        raise ValueError("modified replay")
    raw = pd.read_csv(root / "raw/trades.csv")
    signals = pd.read_csv(root / "forecasts.csv.gz")
    reasons = pd.read_csv(root / "raw/attempts.csv")
    label = pd.read_csv(root / "outcomes.csv.gz")
    data = signals.merge(label, on=["stamp", "asset"], validate="one_to_one")
    candidates = pd.DataFrame(data.loc[data.eligible]).merge(
        reasons, on=["stamp", "asset"], validate="one_to_one"
    )
    training = pd.read_csv(root / "weekly_training.csv")
    later = []
    for row in candidates[candidates.fill_state == "outside"].itertuples():
        idea = proposal(row)
        i = (idea.decision_at - DATA_START) // 60
        a = markets[idea.pair.split("/")[0]].minute[i : i + 6]
        later.append(first_revisit(a, idea.idea()))
    entries = raw.merge(
        candidates,
        on=["stamp", "asset"],
        suffixes=("_sale", "_decision"),
        validate="one_to_one",
    )
    if len(entries) != len(raw) or not np.allclose(
        entries.pnl / entries.cost, entries.net, rtol=0.0, atol=1e-6
    ):
        raise ValueError("candidate return differs from transaction")
    costs = cost_split(raw)
    costs["after_fee_only"] = costs["gross"] - costs["fees"]
    gross_pos = raw.gross > 0
    if len(raw):
        costs["mean_net_on_each_entry"] = float((raw.pnl / raw.cost).mean())
        costs["cost_per_turn_bps"] = (
            10000 * (costs["fees"] + costs["impact"]) / costs["cost"]
        )
        costs["gross_per_turn_bps"] = 10000 * costs["gross"] / costs["cost"]
        costs["flipped_share"] = (
            costs["flipped"] / int(gross_pos.sum()) if gross_pos.any() else None
        )
        costs["traded_days"] = int(((raw.stamp - START) // DAY).nunique())
        costs["traded_clocks"] = int(raw.stamp.nunique())
    by_asset = {str(s): cost_split(g) for s, g in raw.groupby("asset")}
    by_reason = {str(s): cost_split(g) for s, g in raw.groupby("reason")}
    week_means = training["mean"]
    # These are paired outcomes, not recirculating capital or forecasts.
    pairs = pd.DataFrame(candidates.loc[candidates.fill_state == "filled"])
    diagnosis = {
        "all": costs,
        "by_asset": by_asset,
        "by_exit": by_reason,
        "rank": relative_value(pairs),
        "pooled_baseline": sequential_reference(pairs),
        "missed": {
            "outside": len(later),
            "return_by_minute_3": sum(m is not None and m <= 3 for m in later),
            "return_by_minute_5": sum(m is not None for m in later),
        },
        "training": {
            "groups": len(training),
            "positive": int((week_means > 0).sum()),
            "highest_mean": float(week_means.max()),
            "lowest_mean": float(week_means.min()),
            "highest_adjusted": float(training.adjusted.max()),
        },
        "event_candidate_states": candidates.loc[candidates.event_risk, "reason"]
        .value_counts()
        .to_dict(),
    }
    for value in week_means:
        if not math.isfinite(value):
            raise ValueError("nonfinite training estimate")
    return diagnosis


def audit(data: Path, result: Path, archive: Path, tail: Path):
    base = market_panel(data)
    report = diagnostic(result, base)
    if checksums(tail) != json.loads(
        (tail / "hashes.json").read_text(encoding="utf-8")
    ):
        raise ValueError("invalid transfer output")
    extended, manifest = extend(archive, base)
    if manifest != json.loads((tail / "manifest.json").read_text(encoding="utf-8")):
        raise ValueError("transfer data changed")
    report["transfer_verification"] = {
        s: verify_clock(tail / s, extended, Costs(), END, EXT_END)
        for s in ("primary", "raw")
    }
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "result", "archive", "tail"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            audit(args.data, args.result, args.archive, args.tail),
            indent=2,
            allow_nan=False,
        )
    )
