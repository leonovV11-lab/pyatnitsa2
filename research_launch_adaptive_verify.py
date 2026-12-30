"""Offline V21 cross-check from saved inputs, realized labels and the model clock.

Refit via weighted augmented least squares instead of the training solver.
Verify each calibration and forecast, including the right edge. First check
summary.json against the separately published digest to authenticate a run.
"""

from __future__ import annotations

import argparse
import json
from datetime import date as Day
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY, origin
from research_launch_day_study import file_hash, write_rows
from research_launch_holdout_data import _file
from research_launch_okx_verify import checked

TABLES = {
    "forecasts.npz",
    "training.npz",
    "models.npz",
    "equity.npz",
    "days.csv",
    "orders.csv",
    "fills.csv",
    "cuts.csv",
    "inventory.csv",
    "exits.csv",
    "deals.csv",
    "sources.json",
}
FIELDS = (
    "price",
    "limit",
    "trail",
    "old",
    "recent",
    "expected",
    "rank",
    "all_rank",
    "up",
    "low",
    "median",
    "high",
    "p_fill",
    "p_win",
    "change",
    "net",
    "fill",
)
STEP = 6
H = 144
REFIT = 72


def require(cond, why):
    if not cond:
        raise ValueError(why)


def close(a, b, why):
    if np.shape(a) != np.shape(b) or not np.allclose(
        a, b, rtol=1e-10, atol=1e-10, equal_nan=True
    ):
        raise ValueError("inconsistent " + why)


def weighted(t):
    _, idx, n = np.unique(t, return_counts=True, return_inverse=True)
    return 1.0 / (n[idx] * len(n))


def solve(t, x, y):
    w = np.sqrt(weighted(t))[:, None]
    design = np.column_stack([np.ones(len(t)), x])
    # Only the coefficients on nonconstant inputs pay the ridge penalty.
    penalty = np.eye(design.shape[1])[1:] * np.sqrt(0.05)
    rhs = np.vstack((w * y, np.zeros((len(penalty), y.shape[1]))))
    return np.linalg.lstsq(np.vstack((design * w, penalty)), rhs, rcond=None)[0]


def portion(tape, first, stop):
    i, j = np.searchsorted(tape["tick"], [first, stop])
    use = (
        np.isfinite(tape["net"][i:j])
        & np.isfinite(tape["change"][i:j])
        & np.isfinite(tape["fill"][i:j])
    )
    t = tape["tick"][i:j][use]
    x = tape["x"][i:j][use]
    change = tape["change"][i:j][use]
    net = tape["net"][i:j][use]
    fill = tape["fill"][i:j][use]
    y = np.column_stack((np.clip(net, -0.1, 0.1), change, change > 0, fill, net > 0))
    return t, x, y


def regression(data):
    t, x, y = data
    yes = y[:, 3] > 0
    target = y[:, :4].copy()
    target[:, 1] = np.clip(target[:, 1], -0.10, 0.10)
    return np.column_stack((solve(t, x, target), solve(t[yes], x[yes], y[yes, 4:])))


def check_calibration(data, coef, correction, residual):
    t, x, y = data
    pred = coef[0] + x @ coef[1:]
    diff = y - pred
    yes = y[:, 3] > 0
    avg = weighted(t) @ diff
    avg[4] = weighted(t[yes]) @ diff[yes, 4]
    top = []
    unique, starts, counts = np.unique(t, return_counts=True, return_index=True)
    for a, n in zip(starts, counts, strict=True):
        ids = a + np.argsort(-pred[a : a + n, 0], kind="stable")[: int(np.ceil(n / 10))]
        top.append(float(np.mean(diff[ids, 0])))
    avg[0] = sum(top) / len(unique)
    close(avg, correction, "calibration offsets")
    # Floating point roundoff at an exact empirical boundary should not
    # decide which set of matches is valid. Use the stored, checked slopes.
    order = np.argsort(diff[:, 1], kind="stable")
    cum = np.cumsum(weighted(t)[order])
    targets = np.searchsorted(cum, [0.1, 0.5, 0.9])
    close(diff[order[targets], 1], residual, "quantile offsets")


def check_predictions(z, sl, coef, adj, quant):
    x = z["x"][sl]
    p = coef[0, 0] + x @ coef[0, 1:]
    q = coef[1, 0] + x @ coef[1, 1:]
    avg = 0.5 * (p + q)
    pred = avg + adj
    prob = np.clip(pred[:, 2:], 0, 1)
    for k, y in (
        ("old", p[:, 0]),
        ("recent", q[:, 0]),
        ("expected", pred[:, 0]),
        ("up", prob[:, 0]),
        ("p_fill", prob[:, 1]),
        ("p_win", prob[:, 2]),
    ):
        close(z[k][sl], y, k)
    for i, k in enumerate(("low", "median", "high")):
        close(z[k][sl], np.maximum(-1.0, avg[:, 1] + quant[i]), k)
    t = z["tick"][sl]
    good = (
        (z["old"][sl] > 0)
        & (z["recent"][sl] > 0)
        & (z["expected"][sl] > 0)
        & (z["p_fill"][sl] >= 0.4)
    )
    for when in np.unique(t):
        row = np.flatnonzero(t == when)
        order = row[np.argsort(-z["expected"][sl][row], kind="stable")]
        take = order[good[order]]
        require(
            np.array_equal(z["rank"][sl][take], np.arange(1, len(take) + 1))
            and not z["rank"][sl][row[~good[row]]].any(),
            "selection rank",
        )
        require(
            np.array_equal(z["all_rank"][sl][order], np.arange(1, len(order) + 1)),
            "diagnostic rank",
        )


def validate(train, z, models, start, stop):
    names = ("tick", "x", "change", "net", "fill")
    tape = {k: np.concatenate([train[k], z[k]]) for k in names}
    ticks = tape["tick"]
    ids = np.concatenate([train["asset"], z["asset"]])
    require(
        not np.any(ticks % STEP)
        and np.all(np.diff(ticks * 10000 + ids) > 0)
        and np.all(ids < 10000)
        and np.all(ids >= 0),
        "invalid cross-section",
    )
    require(
        np.all(train["tick"] < start)
        and np.all(z["tick"] >= start)
        and np.all(z["tick"] < stop),
        "bad assignment of dates",
    )
    edge = ticks + H > stop
    require(
        all(not np.isfinite(tape[k][edge]).any() for k in ("net", "change", "fill")),
        "unobserved labels",
    )
    require(
        np.array_equal(models["tick"], np.arange(start, stop, REFIT)),
        "wrong training cutoffs",
    )
    errors = []
    for k, when in enumerate(models["tick"]):
        limits = when + np.array([[-49, -29], [-28, -8], [-7, -1]]) * H
        require(np.array_equal(limits, models["window"][k]), "training clocks")
        old, recent, test = (portion(tape, a, b) for a, b in limits)
        i, j = np.searchsorted(z["tick"], [when, when + REFIT])
        sl = slice(i, j)
        require((z["refit"][sl] == when).all(), "wrong model assigned")
        counts = np.array(
            [
                [len(t), len(np.unique(t)), int(y[:, 3].sum())]
                for t, x, y in (old, recent, test)
            ]
        )
        coef = models["coefficients"][k]
        if np.min(counts[:, 2]) == 0:
            require(
                not np.isfinite(coef).any()
                and np.isnan(z["up"][sl]).all()
                and not z["rank"][sl].any()
                and not z["all_rank"][sl].any(),
                "unsupported predictions",
            )
            continue
        require(np.array_equal(counts, models["counts"][k]), "wrong sample counts")
        refit = np.stack([regression(old), regression(recent)])
        close(refit, coef, "model weights")
        errors.append(float(np.max(np.abs(refit - coef))))
        adj = models["adjust"][k]
        residual = models["residual"][k]
        check_calibration(test, coef.mean(0), adj, residual)
        check_predictions(z, sl, coef, adj, residual)
    return {
        "checked": len(z["tick"]),
        "trained_candidates": len(train["tick"]),
        "models": len(errors),
        "cutoffs": len(models["tick"]),
        "max_coefficient_error": max(errors, default=0.0),
        "right_edge": int(edge.sum()),
    }


def day_rows(z, lo, stop):
    rows = []
    idx = np.flatnonzero((z["tick"] >= lo) & (z["tick"] < lo + DAY))
    for i in idx:
        t = int(z["tick"][i])
        status = (
            "edge"
            if t + H > stop
            else "gap"
            if not np.isfinite(z["net"][i])
            else "observed"
        )
        rows.append(
            {
                "time_msk": stamp(t),
                "symbol": str(z["names"][z["asset"][i]]) + "-USDT",
                "status": status,
                "fit_msk": stamp(int(z["refit"][i])),
                **{k: z[k][i] if np.isfinite(z[k][i]) else "" for k in FIELDS},
            }
        )
    return rows


def verify(folder: Path, date: str | None = None, out: Path | None = None):
    p = _file(_root(folder, "summary.json"))
    s = json.loads(_read(p, 200_000), object_pairs_hook=_object)
    require(
        s["venue"] == "OKX spot" and set(s["sha256"]) == TABLES, "not a V21 profile"
    )
    for key in TABLES:
        require(file_hash(_root(folder, key)) == s["sha256"][key], "changed " + key)
    dates = [origin(s[k][:10]) for k in ("first", "stop")]
    require(stamp(dates[0]) == s["first"] and stamp(dates[1]) == s["stop"], "day start")
    a = checked(folder / "training.npz")
    b = checked(folder / "forecasts.npz")
    require(
        np.array_equal(a["names"], b["names"])
        and np.array_equal(a["factors"], b["factors"]),
        "feature map",
    )
    summary = validate(a, b, checked(folder / "models.npz"), *dates)
    require(summary["checked"] == s["quality"]["all"]["count"], "row count")
    require((date is None) == (out is None), "need both date and csv")
    if out is not None and date is not None:
        lo = origin(Day.fromisoformat(date).isoformat())
        require(
            dates[0] <= lo < dates[1] and out.suffix.lower() == ".csv", "bad export"
        )
        rows = day_rows(b, lo, dates[1])
        write_rows(
            _root(out.parent, out.name),
            rows,
            ("time_msk", "symbol", "status", "fit_msk", *FIELDS),
        )
        summary["exported"] = len(rows)
    summary["summary_sha256"] = file_hash(p)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--date")
    p.add_argument("--csv", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    report = verify(a.folder, a.date, a.csv)
    if a.save is not None:
        _save(_root(a.save.parent, a.save.name), report)
    print(report)


if __name__ == "__main__":
    main()
