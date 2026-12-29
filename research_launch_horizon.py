"""Point-in-time, multi-day labels and inputs for the V12 horizon study.

python research_launch_horizon.py ROOT --first -16 --stop 103
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import research_launch_data as archive_data
from research_launch_daily import december
from research_launch_model import groups, identity, inputs
from research_launch_panel import (
    STEP,
    WEEK,
    Archive,
    load_week,
    mark_data,
    safe_npz,
    start,
    weekfile,
)
from research_launch_paths import (
    EPS,
    GAP,
    INACTIVE,
    LIMIT,
    LOST,
    OUTSIDE,
    STOP,
    TRAIL,
    _first,
    _tradeable,
    rates,
)
from research_launch_tail import DECEMBER, FIRST, november, window, write
from research_launch_tail import STOP as LAST

DAY = 288
CUT = WEEK - STEP
TICKS = tuple(range(0, DAY * 5, DAY))
LONG = ("week_to_yesterday", "yesterday_to_4h", "peer_week", "peer_day", "time_left")
PATH = ("entry", "exit", "in_price", "out_price", "net", "why")


def horizon(x, ref, lag=1, trailing=False):
    end = len(x) - 9
    if (
        CUT - end not in TICKS
        or x.shape != (end + 9, len(ref), 9)
        or ref.ndim != 1
        or not (np.isfinite(ref) & (ref > 0)).all()
    ):
        raise ValueError("wrong path boundary or reference")
    _, _, buy, sell = rates(lag)
    opened = x[lag, :, 0]
    active = _tradeable(x[lag])
    filled = active & (np.abs(opened / ref - 1) <= 0.005 + EPS)
    price = np.where(filled, opened, ref)
    close = x[lag:end, :, 3]
    missing = ~np.isfinite(close) | (close <= 0.0)
    stop = close <= price * (0.975 + EPS)
    trail = np.zeros_like(stop)
    if trailing:
        high = np.maximum.accumulate(np.where(missing, 0.0, close), axis=0)
        trail = (high >= price * (1.03 - EPS)) & (close <= high * (0.9875 + EPS))
    event = np.minimum(len(close) - 1, _first(stop | missing | trail))
    col = np.arange(len(ref))
    why = np.select(
        [missing[event, col], stop[event, col], trail[event, col]],
        [GAP, STOP, TRAIL],
        default=LIMIT,
    )
    due = lag + event + 1 + lag
    order = due[None, :] + np.arange(6)[:, None]
    wait = _first(_tradeable(x[order, col]))
    done = wait < 6
    when = due + wait
    received = np.where(done, x[np.minimum(when, len(x) - 1), col, 0], 0.0)
    return {
        "entry": np.where(filled, lag, -1).astype(np.int16),
        "exit": np.where(filled, when, -1).astype(np.int16),
        "in_price": np.where(filled, price, 0.0),
        "out_price": np.where(filled, received, 0.0),
        "net": np.where(filled, received * sell / (price * buy) - 1.0, 0.0),
        "why": np.where(
            filled, np.where(done, why, LOST), np.where(active, OUTSIDE, INACTIVE)
        ).astype(np.int8),
    }


def changes(history):
    """Oldest bar closes five minutes after the seven-day window starts."""
    if history.ndim != 3 or history.shape[0] != WEEK or history.shape[2] != 9:
        raise ValueError("seven closed days required")
    c = history[[0, -DAY - 1, -STEP - 1], :, 3]
    if not (np.isfinite(c) & (c > 0)).all():
        raise ValueError("unavailable boundary close")
    ratios = (c[1:] / c[:-1] - 1.0).T
    return np.column_stack((ratios, ratios - np.median(ratios, axis=0)))


def relative(tick, net):
    if tick.shape != net.shape or not np.isfinite(net).all():
        raise ValueError("invalid outcomes")
    rel = net.astype(float, copy=True)
    weight = np.empty_like(rel)
    for ix in groups(tick):
        rel[ix] -= np.mean(net[ix])
        weight[ix] = 1.0 / len(net[ix])
    return rel, weight


def slices(root, first, stop):
    """Keep adjacent calendar months only, releasing each after the last use."""
    archive = Archive(root / "raw")
    blocks = {}
    for w in range(first, min(FIRST, stop)):
        pos = int(start(w - 1).timestamp()) // 300
        length = WEEK * 2
        months = sorted(
            {
                datetime.fromtimestamp(t * 300, UTC).strftime("%Y-%m")
                for t in (pos, pos + length - 1)
            }
        )
        for old in list(blocks):
            if old not in months:
                del blocks[old]
        symbols = sorted(set().union(*(archive._inventory(m)[0] for m in months)))
        lookup = {s: i for i, s in enumerate(symbols)}
        ids = np.array([archive.names.index(s) for s in symbols], np.int32)
        x = np.full((length, len(symbols), 9), np.nan)
        for month in months:
            if month not in blocks:
                blocks[month] = archive._month(month)
                archive.loaded = archive.buf = None
            base, n = archive_data._calendar(month)
            shift = base // 300 - pos
            a, b = max(0, -shift), min(n, length - shift)
            for j, symbol in enumerate(archive.members[month][0]):
                x[a + shift : b + shift, lookup[symbol]] = blocks[month][a:b, j]
        yield w, archive.names, ids, x
        del x
    blocks.clear()
    if stop > FIRST:
        prev = november(archive)
        dec = december(root / "extra" / "daily", archive.names)
        for w in range(max(FIRST, first), stop):
            offset = int(start(w - 1).timestamp()) // 300 - DECEMBER
            ids, x = window(archive.names, prev, dec, None, offset, WEEK * 2)
            yield w, archive.names, ids, x
            del x


def assemble(rows, x, ids, *, prediction_only=False, clock=TICKS):
    if clock != TICKS and (
        not prediction_only or clock != tuple(range(0, DAY * 5, STEP))
    ):
        raise ValueError("unexpected horizon clock")
    from research_launch_check_horizon import attempt, clock_features

    ref = rows["reference"]
    pieces = []
    for part in groups(rows["tick"]):
        t = int(rows["tick"][part.start])
        if t not in clock:
            continue
        cols = np.searchsorted(ids, rows["asset"][part])
        np.testing.assert_array_equal(ids[cols], rows["asset"][part])
        # Cross-sectional features use liquid peers, including non-candidates.
        known = x[t : t + WEEK, cols]
        np.testing.assert_array_equal(known[-1, :, 3], ref[part])
        predictors = changes(known)
        for j in {0, len(cols) // 2, len(cols) - 1}:
            np.testing.assert_allclose(
                predictors[j], clock_features(known, j), rtol=0.0, atol=1e-14
            )
        eligible = np.flatnonzero(rows["eligible"][part])
        ix = part.start + eligible
        if not len(ix):
            continue
        early = predictors[eligible]
        d = {
            k: rows[k][ix]
            for k in (
                "tick",
                "asset",
                "reference",
                "turnover",
                "features",
            )
        }
        d["momentum"] = np.column_stack((early, np.full(len(ix), (CUT - t) / WEEK)))
        d["background"] = np.repeat(
            np.median(predictors[:, :2], 0)[None, :], len(ix), axis=0
        )
        if prediction_only:
            pieces.append(d)
            continue
        d.update(early=rows["early"][ix], lead=rows["lead"][ix])
        # Labels are generated only once the candidates and input rows are frozen.
        future = x[WEEK + t : WEEK + CUT + 9, cols[eligible]]
        for lag, trail, prefix in (
            (1, False, ""),
            (1, True, "trail_"),
            (3, False, "stress_"),
        ):
            trial = horizon(future, ref[ix], lag, trail)
            independent = [
                attempt(future[:, j], float(ref[i]), lag, trail)
                for j, i in enumerate(ix)
            ]
            for k, values in trial.items():
                np.testing.assert_allclose(
                    values,
                    [q[k] for q in independent],
                    rtol=0,
                    atol=1e-13 if k == "net" else 0.0,
                )
                d[prefix + k] = values
        for k in PATH:
            d["daily_" + k] = rows[k][ix]
        pieces.append(d)
    if not pieces:
        raise ValueError("no daily observations")
    obs = inputs(rows)
    keep = np.isin(obs["tick"], clock)
    cut = {k: a[keep] for k, a in obs.items()}
    combined = {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    if identity(cut) != identity(combined):
        raise ValueError("subset differs from V6 inputs")
    return {
        **combined,
        "parent": identity(obs),
        "select": keep,
        "names": rows["names"],
        "week": rows["week"],
    }


def build(root: Path, first, stop):
    if not -16 <= first < stop <= LAST:
        raise ValueError("outside study dates")
    dest = root / "horizon12" / "panel"
    pins = {}
    for w, names, ids, x in slices(root, first, stop):
        source = (root if w < FIRST else root / "extra8") / "study"
        rows = load_week(source, w)
        marks = mark_data(source, w)
        if names != tuple(rows["names"]):
            raise ValueError("changed symbol mapping")
        # Adjacent months may bring all-NaN columns. Compare all shared marks.
        i = np.searchsorted(marks["ids"], ids)
        np.testing.assert_array_equal(marks["ids"][i], ids)
        np.testing.assert_array_equal(marks["marks"][:, i], x[WEEK:, :, 3])
        week = assemble(rows, x, ids)
        name = weekfile(w)
        safe_npz(dest / name, **week)
        pins[name] = {
            "sha256": hashlib.sha256((dest / name).read_bytes()).hexdigest(),
            "rows": len(week["tick"]),
            "checked_paths": len(week["tick"]) * 3,
        }
        print("checked", w, len(week["tick"]), flush=True)
        del x, marks, rows, week
    write(dest / f"manifest_{first}_{stop}.json", pins)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    a = cli.parse_args()
    build(a.root, a.first, a.stop)
