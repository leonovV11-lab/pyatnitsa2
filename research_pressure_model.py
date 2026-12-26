"""Point-in-time panel, mature labels and forward-only weekly estimation.

Feature rows and realised outcomes are separate inputs to the simulator.
Every clock tick includes all registered symbols, including invalid windows.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from pressure_policy import (
    DAY,
    HORIZON,
    MSK,
    STEP,
    WEEK,
    Interest,
    Pressure,
    Stats,
    admission,
    calculate,
    outcome_stats,
    risk_event,
)
from research_pressure_data import DATA_START, END, FIVE, START, Market
from research_pressure_execution import Costs, PathResult, trace

BLOCKS = ("liquid", "regime", "relative", "impulse", "setup")


def _windows(x: np.ndarray, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, 48, axis=0)[:: STEP // FIVE][
        :n
    ].swapaxes(-2, -1)


def features(
    asset: str, series: Market, btc: Market, *, end: int = END
) -> pd.DataFrame:
    stamps = np.arange(DATA_START + 48 * FIVE, end, STEP)
    n = len(stamps)
    a = _windows(series.five[:, :5], n)
    b = _windows(btc.five[:, :5], n)
    if len(a) != n or len(b) != n:
        raise ValueError("missing input window")
    raw = calculate(a, b)
    for market in (series, btc):
        ok = market.agreement & (market.five[:, 5] > 0)
        clean = np.lib.stride_tricks.sliding_window_view(ok, 48)[::6][:n].all(axis=1)
        raw["valid"] &= clean
        raw["eligible"] &= clean
    group = 2 * (raw["btc4"] > 0).astype(int) + (raw["volatility"] >= 0.03).astype(int)
    price_key = group * 2 + (raw["excess"] > 0).astype(int)
    # No forward price is read when computing the input arrays above.
    labels = np.full(n, np.nan)
    idx = (stamps + HORIZON - DATA_START) // FIVE - 1
    known = (stamps + HORIZON <= end) & (idx < len(series.five))
    valid = known.copy()
    valid[known] &= series.agreement[idx[known]] & (
        series.five[idx[known], 4:] > 0
    ).all(axis=1)
    valid &= raw["valid"]
    labels[valid] = series.five[idx[valid], 3] / raw["reference"][valid] - 1
    hour = a[:, -1, 3] / a[:, -12, 0] - 1
    four = a[:, -1, 3] / a[:, 0, 0] - 1
    return pd.DataFrame(
        {
            "asset": asset,
            "stamp": stamps,
            **raw,
            "group": group,
            "price_key": price_key,
            "hour": hour,
            "four": four,
            "actual6h": labels,
        }
    )


def build_panel(
    markets: dict[str, Market], *, workers: int = 4, end: int = END
) -> pd.DataFrame:
    if not 1 <= workers <= 16 or "BTC" not in markets or len(markets) < 2:
        raise ValueError("need BTC and at least one other market")
    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="closed-bars"
    ) as pool:
        frames = list(
            pool.map(
                lambda s: features(s, markets[s], markets["BTC"], end=end), markets
            )
        )
    df = pd.concat(frames, ignore_index=True).sort_values(
        ["stamp", "asset"], ignore_index=True
    )
    if (
        df.duplicated(["stamp", "asset"]).any()
        or not (df.groupby("stamp").size() == len(markets)).all()
    ):
        raise ValueError("partial observation clock")
    # Same-clock peer return, excluding the asset itself. Diagnostic only.
    for col in ("hour", "four"):
        values = df[col].where(df["valid"])
        common = values.groupby(df["stamp"])
        count = pd.Series(common.transform("count"), index=df.index, dtype=float) - 1
        df["peer_" + col] = (common.transform("sum") - values) / count.where(count > 0)
    df["peer_gate"] = (
        df.valid
        & df.liquid
        & df.setup
        & df.impulse
        & (df.hour >= -0.012)
        & (df.hour <= 0.016)
        & (df.hour >= df.peer_hour - 0.0015)
        & (df.peer_hour > -0.01)
        & (df.peer_four > -0.025)
    )
    df["trend"] = df.valid & df.liquid & (df.hour > 0)
    return df


def _distribution(y: np.ndarray, days: np.ndarray) -> tuple:
    day_ids, counts = np.unique(days, return_inverse=False, return_counts=True)
    mass = 1.0 / counts[np.searchsorted(day_ids, days)]
    mass /= mass.sum()
    order = np.argsort(y)
    cuts = np.searchsorted(np.cumsum(mass[order]), [0.1, 0.5, 0.9])
    quantiles = y[order[cuts]]
    up = float(mass[y > 0].sum())
    down = float(mass[y < 0].sum())
    return (len(y), len(day_ids), up, down, float(y @ mass), *quantiles)


def forecast_prices(
    panel: pd.DataFrame, start: int = START, end: int = END
) -> pd.DataFrame:
    """No price outcome from inside the 24-hour embargo can affect that week."""
    stamps = panel.stamp.to_numpy(dtype=np.int64)
    actual = panel.actual6h.to_numpy(dtype=float)
    use = panel.valid.to_numpy(dtype=bool)
    records = np.full((len(panel), 8), np.nan)
    for idx in panel.groupby(["asset", "price_key"], observed=True).indices.values():
        indices = np.asarray(idx)
        indices = indices[use[indices]]
        indices = indices[np.argsort(stamps[indices])]
        ts = stamps[indices]
        if not len(ts):
            continue
        for week in range(start, end, WEEK):
            l, r = np.searchsorted(ts, [week, week + WEEK])
            if r == l:
                continue
            i, j = np.searchsorted(
                ts, [week - 26 * WEEK - HORIZON, week - DAY - HORIZON]
            )
            known = indices[i:j]
            known = known[np.isfinite(actual[known])]
            if not len(known):
                continue
            records[indices[l:r]] = _distribution(
                actual[known], (stamps[known] + HORIZON + MSK) // DAY
            )
    columns = [
        "train_count",
        "train_days",
        "p_up",
        "p_down",
        "price_mean",
        "q10",
        "q50",
        "q90",
    ]
    output = pd.DataFrame(records, columns=pd.Index(columns), index=panel.index)
    output["direction"] = np.select(
        [output.p_up > output.p_down, output.p_up < output.p_down, output.p_up.notna()],
        ["up", "down", "flat"],
        default="missing",
    )
    return output.loc[(stamps >= start) & (stamps < end)]


def proposal(row) -> Pressure:
    return Pressure(
        int(row.stamp),
        row.asset + "/USDT",
        float(row.reference),
        float(row.pressure),
        float(row.distance),
        float(row.turnover),
        bool(row.eligible),
        int(row.group),
    )


def label(item: Pressure, market: Market, costs: Costs, end: int = END) -> PathResult:
    i = (item.decision_at - DATA_START) // 60
    n = (end - DATA_START) // 60
    # Start with one extra hour to handle minutes with no prints. Extend if needed.
    stop = min(n, i + HORIZON // 60 + costs.delay + 61)
    result = trace(market.minute[i:stop], item.idea(), costs)
    if result.reason == "open" and stop < n:
        result = trace(market.minute[i:n], item.idea(), costs)
    return result


def collect(panel: pd.DataFrame, markets: dict[str, Market], *, end: int = END):
    costs = Costs()
    completed: dict[int, list[Interest]] = defaultdict(list)
    observations = []
    for row in panel[panel.eligible & (panel.stamp < end - HORIZON)].itertuples():
        item = proposal(row)
        trial = label(item, markets[item.pair.split("/")[0]], costs, end)
        net = trial.net(costs.fee)
        legs = {s.kind for s in trial.sales}
        release = item.decision_at + trial.mature * 60 if trial.mature else None
        observations.append(
            (
                row[0],
                trial.reason,
                release,
                net,
                "tp1" in legs,
                "tp2" in legs,
                "stop" in legs,
            )
        )
        if net is not None and release is not None:
            completed[item.regime_key].append(
                Interest(release, net, "tp1" in legs, "tp2" in legs, "stop" in legs)
            )
    realised = pd.DataFrame(
        observations,
        columns=pd.Index(["idx", "fill_state", "matured", "net", "tp1", "tp2", "stop"]),
    ).set_index("idx")
    return completed, realised


def trade_table(
    samples: dict[int, list[Interest]], start: int = START, end: int = END
) -> dict[tuple[int, int], Stats]:
    return {
        (t, g): outcome_stats(samples.get(g, ()), t)
        for t in range(start, end, WEEK)
        for g in range(4)
    }


def fit(
    panel: pd.DataFrame,
    markets: dict[str, Market],
    news: tuple[int, ...],
    *,
    start: int = START,
    end: int = END,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    history, realised = collect(panel, markets, end=end)
    lookup = trade_table(history, start, end)
    rows = [
        {
            "week": week,
            "group": g,
            **asdict(s),
            "adjusted": s.adjusted,
            "admitted": admission(s),
        }
        for (week, g), s in lookup.items()
    ]
    table = pd.DataFrame(rows)
    predictions = forecast_prices(panel, start, end)
    chosen = panel.loc[predictions.index].copy()
    chosen["week"] = start + ((chosen.stamp - start) // WEEK) * WEEK
    chosen["event_risk"] = chosen.stamp.map(
        {int(t): risk_event(int(t), news) for t in chosen.stamp.unique()}
    )
    chosen = chosen.join(predictions).join(
        table.set_index(["week", "group"]), on=["week", "group"], validate="many_to_one"
    )
    # Win estimates belong to executable setups only. Other rows carry only the price prediction.
    chosen["admitted"] &= chosen.eligible & (chosen.stamp < end - HORIZON)
    for name in ("p_win", "p_tp1", "p_tp2", "p_stop", "mean", "se", "adjusted"):
        chosen.loc[(~chosen.eligible) | (chosen.n == 0), name] = np.nan
    labels = chosen[["asset", "stamp", "actual6h"]].join(realised)
    return chosen.drop(columns="actual6h"), labels, table
