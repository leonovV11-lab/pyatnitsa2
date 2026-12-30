"""Reconstruct frozen forecasts from historical arrays and verify their timing.

The audit uses separate calendar-day logic, offsets, equal-slice averages,
cross-sectional ranking, classifier construction and conditional payoffs.
The classifier engine and preset are shared. Source bytes are first checked
against pinned archives. Price paths and cash are checked separately.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib
import io
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_features import FACTORS
from research_launch_adaptive_verify import require
from research_launch_barrier_fit import COLUMNS
from research_launch_barrier_rates import FIELDS
from research_launch_barrier_scores import inputs_for_study
from research_launch_barrier_study import TABLES
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash
from research_launch_flow_history import calendar
from research_launch_flow_tape import FLOW
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_model import SETTINGS
from research_launch_okx_source import active, sha


def intervals(t):
    return (t - 49 * DAY // 2, t - 5 * DAY), (t - 9 * DAY // 2, t - DAY // 2)


def lagged(rows, names, ticks, ids):
    zone = timezone(timedelta(hours=8))
    days = defaultdict(dict)
    calendar_id = {c: i for i, c in enumerate(names)}
    for name, ms, rate in rows:
        if name not in calendar_id:
            continue
        date = datetime.fromtimestamp(ms / 1000, zone)
        day = days[(date.date().toordinal(), calendar_id[name])]
        require(
            date.hour not in day
            and not (date.minute or date.second or date.microsecond),
            "ambiguous rate time",
        )
        day[date.hour] = rate
    first = datetime.fromisoformat("2026-07-01").date().toordinal()
    end = datetime.fromisoformat("2026-12-29").date().toordinal()
    data = np.full((end - first + 1, len(names)), np.nan)
    for (d, i), values in days.items():
        hours = sorted(values)
        if (
            first < d < end
            and len(hours) in (3, 6, 12, 24)
            and hours == list(range(0, 24, 24 // len(hours)))
        ):
            data[d - first, i] = math.fsum(values.values()) * 10000
    a, inv = np.unique(ticks, return_inverse=True)
    # Midnight of day d is three *whole* days after the end of day d-4.
    ix = np.array(
        [
            datetime.fromtimestamp(int(t) * 300, zone).date().toordinal() - first - 4
            for t in a
        ],
        dtype=np.int64,
    )[inv]
    v = np.full((len(ids), 3), np.nan)
    for j in range(3):
        k = ix - j
        usable = (k >= 0) & (k < len(data))
        v[usable, j] = data[k[usable], ids[usable]]
    return np.stack(
        (v[:, 0], v[:, 0] + v[:, 1] + v[:, 2], v[:, 0] - (v[:, 1] + v[:, 2]) / 2),
        axis=1,
    )


def average(t, v):
    _, ix, n = np.unique(t, return_index=True, return_counts=True)
    return np.mean(np.add.reduceat(np.asarray(v, dtype=float), ix) / n)


def shifts(t, fill, event, net, pf, ph):
    take = []
    _, a, n = np.unique(t, return_index=True, return_counts=True)
    for k, m in zip(a, n, strict=True):
        best = sorted(range(k, k + m), key=lambda i: -ph[i])[: math.ceil(int(m) / 10)]
        take.extend(best)
    chosen = np.asarray(take, dtype=np.int64)
    paid = chosen[fill[chosen] == 1]
    target = event[paid] == 1
    yes = paid[target]
    no = paid[~target]
    if not len(yes) or not len(no):
        return None
    return np.array(
        [
            average(t, fill - pf),
            average(t[paid], target - ph[paid]),
            average(t[yes], net[yes]),
            average(t[no], net[no]),
            average(t[yes], net[yes] > 0),
            average(t[no], net[no] > 0),
        ]
    ), {"cal_top": len(chosen), "cal_bought": len(paid), "cal_hit": len(yes)}


def check_predictions(values, saved):
    require(set(values) == set(saved), "field mismatch")
    error = 0.0
    for k, a in values.items():
        b = saved[k]
        require(a.shape == b.shape, "shape mismatch " + k)
        if a.dtype.kind in "iub" or k.endswith("rank"):
            require(np.array_equal(a, b), "integer mismatch " + k)
            continue
        require(
            np.array_equal(np.isnan(a), np.isnan(b))
            and not (np.isinf(a).any() or np.isinf(b).any()),
            "unknowns differ " + k,
        )
        delta = float(np.max(abs(a - b)[np.isfinite(a)], initial=0.0))
        require(delta < 1e-10, "value mismatch " + k)
        error = max(error, delta)
    return error


def refit(t, x, y):
    if np.all(y == y[0]):
        c = float(y[0])
        return sha(str(c).encode()), lambda q: np.full(len(q), c)
    pkg = importlib.import_module("lightgbm")
    require(pkg.__version__ == "4.6.0", "wrong library")
    _, inv, counts = np.unique(t, return_inverse=True, return_counts=True)
    w = 1.0 / (len(counts) * counts[inv])
    params = dict(SETTINGS, objective="binary")
    dataset = pkg.Dataset(
        np.ascontiguousarray(x),
        label=y.astype(float),
        weight=w / w.mean(),
        params=params,
    )
    model = pkg.train(params, dataset, num_boost_round=60)
    return sha(model.model_to_string().encode()), lambda q: np.asarray(
        model.predict(q, num_threads=2)
    )


def rankings(t, score):
    one = np.zeros(len(t), dtype=np.int16)
    all_rows = one.copy()
    _, offsets, counts = np.unique(t, return_index=True, return_counts=True)
    for a, n in zip(offsets, counts, strict=True):
        keys = [j for j in range(a, a + n) if np.isfinite(score[j])]
        for rank, k in enumerate(sorted(keys, key=lambda i: -score[i]), 1):
            all_rows[k] = rank
            if score[k] > 0:
                one[k] = rank
    return one, all_rows


def predictions(d, z, x, record):
    t = z["tick"]
    fill = z["fill"]
    net = z["net"]
    event = z["event"]
    (left, right), (c0, c1) = intervals(d)
    ready = np.isfinite(x[:, : min(21, x.shape[1])]).all(axis=1)
    valid = np.isfinite(net) & np.isfinite(fill) & ready
    train = np.flatnonzero((t >= left) & (t < right) & valid)
    held = np.flatnonzero((t >= c0) & (t < c1) & valid)
    paid = train[fill[train] == 1]
    out = np.flatnonzero((t >= d) & (t < d + DAY))
    result = {k: np.full(len(out), np.nan) for k in COLUMNS}
    difference = 0.0
    if len(paid) and len(held):
        require(
            t[train[-1]] + 144 < c0 and t[held[-1]] + 144 < d, "unavailable outcomes"
        )
        upper = event[paid] == 1
        a, pfill = refit(t[train], x[train], fill[train])
        b, phit = refit(t[paid], x[paid], upper)
        stat = shifts(
            t[held], fill[held], event[held], net[held], pfill(x[held]), phit(x[held])
        )
        if stat is not None:
            if record is None or record["tick"] != d:
                raise ValueError("missing refit")
            require(
                (a, b) == (record["fill_sha256"], record["hit_sha256"]),
                "changed classifier",
            )
            cal, counts = stat
            counts.update(
                training=len(train),
                filled=len(paid),
                target=int(upper.sum()),
                held=len(held),
            )
            require(counts == record["counts"], "changed slice statistics")
            priors = np.array(
                [
                    average(t[train], fill[train]),
                    average(t[paid], upper),
                    average(t[paid], net[paid] > 0),
                ]
            )
            difference = check_predictions(
                {"calibration": cal, "prior": priors},
                {k: np.asarray(record[k]) for k in ("calibration", "prior")},
            )
            idx = ready[out]
            if idx.any():
                current = out[idx]
                af, ah, yes, no, win, lose = cal
                fp = pfill(x[current])
                hp = phit(x[current])
                f = np.clip(fp + af, 0, 1)
                h = np.clip(hp + ah, 0, 1)
                ret = h * yes + (1 - h) * no
                expected = f * ret
                row = {
                    "p_fill": f,
                    "p_hit": h,
                    "conditional": ret,
                    "p_win": np.clip(h * win + (1 - h) * lose, 0, 1),
                    "score": expected * np.minimum(z["limit"][current], 100.0),
                    "expected": expected,
                    "prior_fill": priors[0],
                    "prior_hit": priors[1],
                    "prior_win": priors[2],
                    "raw_fill": fp,
                    "raw_hit": hp,
                }
                for key, value in row.items():
                    result[key][idx] = value
        else:
            require(record is None, "unavailable calibration used")
    else:
        require(record is None, "empty learning set")
    result["rank"], result["all_rank"] = rankings(t[out], result["score"])
    return result, difference


def verify(
    folder: Path, previous: Path, paths: Path, rates: Path, pin: str, progress=None
):
    def read(name, maximum=300000):
        return json.loads(
            _read(_file(_root(folder, name)), maximum), object_pairs_hook=_object
        )

    require(file_hash(_file(_root(folder, "summary.json"))) == pin, "different ledger")
    doc = read("summary.json")
    series = doc["series"]
    _, start, stop = calendar(series)
    require(
        (doc["venue"], doc["first"], doc["stop"], doc["primary"])
        == ("OKX spot", stamp(start), stamp(stop), "main")
        and set(doc["sha256"]) == TABLES,
        "wrong scenario",
    )
    for k in TABLES:
        require(
            doc["sha256"][k] == file_hash(_file(_root(folder, k))),
            "changed ledger " + k,
        )
    source = read("sources.json")
    record = read("record.json")
    require(
        record["series"] == series
        and set(record["sha256"]) == {"forecasts.npz", "models.json", "sources.json"}
        and all(v == doc["sha256"][k] for k, v in record["sha256"].items()),
        "wrong forecast pin",
    )
    z, info = inputs_for_study(
        previous, paths, doc["receipt_sha256"], rates, source["rates_sha256"], series
    )
    require(info == source, "source manifest")
    body = _read(_file(_root(rates.parent, rates.name)), 15_000_000)
    require(sha(body) == source["rates_sha256"], "new rates")
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
        raw = stream.read(50_000_001)
    require(len(raw) <= 50_000_000, "oversized rates")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    require(next(rows) == ["coin", "ts_ms", "rate"], "unexpected settlements")
    names = tuple(active())
    rate = lagged(
        ((k, int(t), float(f)) for k, t, f in rows), names, z["tick"], z["asset"]
    )
    gap = check_predictions({"rates": rate}, {"rates": z["rates"]})
    del raw, body, rows
    saved = unpack(folder / "forecasts.npz")
    for k, v in (
        ("names", names),
        ("factors", FACTORS),
        ("flow_fields", FLOW),
        ("funding_fields", FIELDS),
    ):
        require(tuple(saved.pop(k)) == tuple(v), "changed metadata")
    t = z["tick"]
    ix = t >= start
    check_predictions({k: v[ix] for k, v in z.items()}, {k: saved.pop(k) for k in z})
    require(
        record["rows"] == int(ix.sum())
        and (record["start"], record["stop"]) == (stamp(start), stamp(stop)),
        "unexpected coverage",
    )
    require(
        np.array_equal(saved.pop("refit"), start + (t[ix] - start) // DAY * DAY),
        "changed forecast vintage",
    )
    require(len(saved) == 3 * (len(COLUMNS) + 2), "unknown predictions")
    models = read("models.json", 2_000_000)
    require(len(models) * DAY == stop - start, "missing daily refits")
    impulse = z["flow"][:, [0, 3]].mean(axis=1)
    interactions = np.clip(z["x"][:, [0, 4]], -2, 2) * impulse[:, None]
    x = np.column_stack([z["x"], z["flow"], interactions, rate])
    del rate, interactions, impulse
    z = {k: z[k] for k in ("tick", "net", "fill", "limit", "event")}
    counts = 0
    bias = delta = 0.0
    for m, d in zip(models, range(start, stop, DAY), strict=True):
        if progress:
            progress(d)
        require(
            m["tick"] == d
            and m["day"] == stamp(d)
            and m["intervals"] == [list(a) for a in intervals(d)],
            "different training windows",
        )
        a, b = np.searchsorted(t[ix], [d, d + DAY])
        for tag, n in (("main", 24), ("takers", 21), ("candles", 13)):
            vals, err = predictions(d, z, x[:, :n], m[tag])
            prefix = "" if tag == "main" else tag + "_"
            e = check_predictions(vals, {k: saved[prefix + k][a:b] for k in vals})
            bias = max(bias, err)
            delta = max(delta, e)
            counts += int(m[tag] is not None)
    return {
        "series": series,
        "summary": pin,
        "days": len(models),
        "rows": int(ix.sum()),
        "forecasts_compared": 3 * int(ix.sum()),
        "source_rows": len(t),
        "recreated_models": 2 * counts,
        "max_forecast_error": delta,
        "max_calibration_error": bias,
        "max_rates_error": gap,
        "right_edge_rows": int((t + 144 > stop).sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("paths", type=Path)
    p.add_argument("rates", type=Path)
    p.add_argument("pin")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    result = verify(
        a.folder,
        a.previous,
        a.paths,
        a.rates,
        a.pin,
        lambda t: print(stamp(t), flush=True),
    )
    if a.save:
        _save(_root(a.save.parent, a.save.name), result)
    print(result)


if __name__ == "__main__":
    main()
