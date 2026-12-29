"""Recompute neighbours from the saved numerical features, without the model.

python research_launch_okx_verify.py RESULTS --date 2026-12-15 --csv day.csv
Check the externally trusted summary hash first. This audit checks its files
and the forecast calculations. It cannot authenticate upstream exchange data.
"""

from __future__ import annotations

import argparse
import json
from datetime import date as Day
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root
from research_launch_day_source import DAY, origin
from research_launch_day_study import file_hash, write_rows
from research_launch_holdout_data import _file
from research_launch_panel import read_npz

TABLES = {
    "days.csv",
    "deals.csv",
    "orders.csv",
    "fills.csv",
    "hours.csv",
    "bounds.csv",
    "bound_days.csv",
    "forecasts.npz",
    "training.npz",
    "equity.npz",
    "sources.json",
}
FIELDS = (
    "price",
    "hour",
    "day",
    "beta",
    "up",
    "low",
    "median",
    "high",
    "p_fill",
    "p_win",
    "expected",
    "score",
    "old",
    "recent",
    "rank",
    "forced",
    "liquid",
    "carry",
    "count",
    "change",
    "net",
    "filled",
)
COLUMNS = ("msk", "symbol", "status", "direction", *FIELDS)
WINDOW = 72


def check(a, b, key):
    if not np.allclose(a, b, atol=1e-12, rtol=1e-12, equal_nan=True):
        raise ValueError("inconsistent " + key)


def panel(x):
    ts = x["tick"]
    if np.any(np.diff(ts) < 0) or np.any(
        (np.diff(ts) == 0) & (np.diff(x["asset"]) <= 0)
    ):
        raise ValueError("invalid prediction order")
    times, idx = np.unique(ts, return_index=True)
    ends = np.r_[idx[1:], len(ts)]
    return {int(t): slice(i, j) for t, i, j in zip(times, idx, ends, strict=True)}


def audit(x, h, start: int, stop: int):
    past = panel(h)
    current = panel(x)
    if (
        start >= stop
        or (stop - start) % DAY
        or any(t % 12 or not start <= t < stop for t in current)
        or any(t % 12 or not start - 84 * WINDOW <= t <= stop - WINDOW for t in past)
    ):
        raise ValueError("foreign prediction time")
    nchecked = nlinks = 0
    for t, q in current.items():
        z = x["factors"][q]
        n = len(z)
        rows = np.arange(n)[:, None]
        if t + WINDOW <= stop:
            if t not in past:
                raise ValueError("omitted mature forecast")
            for k in (
                "asset",
                "factors",
                "hour",
                "day",
                "price",
                "beta",
                "change",
                "net",
                "filled",
            ):
                check(x[k][q], h[k][past[t]], k)
        elif any(not np.isnan(x[k][q]).all() for k in ("change", "net", "filled")):
            raise ValueError("invented tail label")

        # For each non-overlapping prior time find the closest feature row.
        # Rebuild distances directly rather than using the signal code.
        matches = []
        errors = []
        for u in range(t - WINDOW, t - 85 * WINDOW, -WINDOW):
            if u not in past:
                continue
            p = past[u]
            diff = z[:, None, :] - h["factors"][p][None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            j = np.argmin(d2, axis=1)
            matches.append(j + p.start)
            errors.append(d2[np.arange(n), j])
        if len(matches) < 42:
            if (x["times"][q] != -1).any() or np.isfinite(x["score"][q]).any():
                raise ValueError("not enough matching history")
            nchecked += n
            continue
        err = np.array(errors).T
        # The input was newest first, so stable sorting uses the latest
        # timestamp on a distance tie. Restore chronological order.
        j = np.sort(np.argsort(err, axis=1, kind="stable")[:, :42], axis=1)[:, ::-1]
        loc = np.array(matches).T[rows, j]
        for k, u in [("times", "tick"), ("symbols", "asset")]:
            if not np.array_equal(x[k][q], h[u][loc]):
                raise ValueError("wrong neighbour " + k)
        check(x["distance"][q], np.sqrt(err[rows, j]), "distance")
        if np.any(h["tick"][loc] + WINDOW > t) or np.any(
            np.diff(h["tick"][loc], axis=1) < WINDOW
        ):
            raise ValueError("lookahead or overlap")
        ret = h["change"][loc]
        count = np.isfinite(ret).sum(1)
        check(x["count"][q], count, "count")
        valid = count > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            check(x["up"][q], (ret > 0).sum(1) / count, "up")
            amount = h["net"][loc]
            done = h["filled"][loc] > 0
            check(x["p_win"][q], ((amount > 0) & done).sum(1) / done.sum(1), "p_win")
        check(x["p_fill"][q], done.mean(1), "p_fill")
        check(x["expected"][q], amount.mean(1), "expected")
        if valid.any():
            interval = np.nanpercentile(ret[valid], [10, 50, 90], axis=1)
            for k, w in zip(("low", "median", "high"), interval, strict=True):
                check(x[k][q][valid], w, k)
        a = np.clip(amount, -0.05, 0.05)
        early = a[:, :21].mean(1)
        late = a[:, 21:].mean(1)
        scores = a.mean(1)
        for k, w in (("score", scores), ("old", early), ("recent", late)):
            check(x[k][q], w, k)
        for k, permitted in (
            ("forced", valid),
            ("rank", valid & (early > 0) & (late > 0)),
        ):
            picks = sorted(
                np.flatnonzero(permitted), key=lambda i: (-scores[i], x["asset"][q][i])
            )[:9]
            expected = np.zeros(n)
            expected[picks] = np.arange(1, len(picks) + 1)
            check(x[k][q], expected, k)
        nchecked += n
        nlinks += loc.size
    return {"checked": nchecked, "matches": nlinks}


def selection(x, start: int, stop: int, final: int):
    i, j = np.searchsorted(x["tick"], [start, stop])
    for row in range(i, j):
        t = int(x["tick"][row])
        coin = str(x["names"][x["asset"][row]])
        if not coin.isalnum():
            raise ValueError("invalid symbol")
        med = x["median"][row]
        status = (
            "censored"
            if t + WINDOW > final
            else ("observed" if np.isfinite(x["change"][row]) else "missing")
        )
        yield {
            "msk": stamp(t),
            "symbol": coin + "-USDT",
            "status": status,
            "direction": int(np.sign(med)) if np.isfinite(med) else "",
            **{k: x[k][row].item() if np.isfinite(x[k][row]) else "" for k in FIELDS},
        }


def checked(p):
    with ZipFile(_file(p)) as z:
        if (
            len(z.filelist) > 50
            or len(set(z.namelist())) != len(z.filelist)
            or sum(f.file_size for f in z.filelist) > 250_000_000
        ):
            raise ValueError("invalid archive size")
    return read_npz(p)


def verify(folder: Path, *, date: str | None = None, out: Path | None = None):
    src = _root(folder.parent, folder.name)
    s = json.loads(
        _read(_file(src / "summary.json"), 300000), object_pairs_hook=_object
    )
    start, stop = origin(s["first"][:10]), origin(s["stop"][:10])
    if (
        s["venue"] != "OKX spot"
        or set(s["sha256"]) != TABLES
        or (date is None) != (out is None)
        or stamp(start) != s["first"]
        or stamp(stop) != s["stop"]
    ):
        raise ValueError("wrong run or export request")
    first = origin(Day.fromisoformat(date).isoformat()) if date is not None else start
    if not start <= first < stop:
        raise ValueError("requested day outside run")
    for k in TABLES:
        if file_hash(src / k) != s["sha256"][k]:
            raise ValueError("changed " + k)
    x, h = checked(src / "forecasts.npz"), checked(src / "training.npz")
    if any(not np.array_equal(x[k], h[k]) for k in ("names", "factor_names")):
        raise ValueError("wrong feature schema")
    result = audit(x, h, start, stop)
    if result["checked"] != s["quality"]["all"]["count"]:
        raise ValueError("forecast count mismatch")
    if out is not None:
        if out.suffix.lower() != ".csv":
            raise ValueError("CSV file name required")
        rows = list(selection(x, first, first + DAY, stop))
        write_rows(_root(out.parent, out.name), rows, COLUMNS)
        result["exported"] = len(rows)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--date")
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    print(verify(a.folder, date=a.date, out=a.csv))


if __name__ == "__main__":
    main()
