"""Build chronological pre-trade forecasts from public historical data only.

The market array is immutable. Only completed examples preceding a model
cutoff can affect that model. Probability heads use no outcomes from the
tested slice. The later portfolio replay uses a separate, restricted reader.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_features import FACTORS as FACTOR_NAMES
from research_launch_adaptive_features import LIFE, STEP
from research_launch_adaptive_fit import TRAIN
from research_launch_adaptive_verify import require
from research_launch_barrier_event import LABELS
from research_launch_barrier_fit import Model, assess, fingerprint, fit, split
from research_launch_barrier_paths import FACTORS, read_data
from research_launch_barrier_rates import FIELDS, available, load
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash
from research_launch_flow_history import calendar
from research_launch_flow_tape import FLOW
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_okx_source import active, sha
from research_launch_panel import safe_npz

METHODS = {"main": 24, "candles": 13, "takers": 21}
PINS = ("models.json", "sources.json", "forecasts.npz")


def hydrate(s: dict, y: dict, stop: int):
    for k in ("tick", "asset"):
        require(np.array_equal(s[k], y[k]), "shifted label keys")
    for k in LABELS:
        require(y[k].shape == s["tick"].shape, "missing outcome")
    edge = s["tick"] + LIFE > stop
    for k in ("net", "fill", "event", "change"):
        require(np.isnan(y[k][edge]).all(), "unmatured label")
    return {**s, **{k: y[k] for k in LABELS}}


def design(z: dict):
    f = z["flow"]
    r = z["rates"]
    x = z["x"]
    n = len(x)
    if (
        f.shape != (n, 6)
        or r.shape != (n, 3)
        or x.shape != (n, 13)
        or not np.isfinite(x).all()
        or np.isinf(r).any()
        or not (np.isnan(f).all(1) | (abs(f) <= 1).all(1)).all()
    ):
        raise ValueError("market source integrity")
    pressure = (f[:, 0] + f[:, 3]) * 0.5
    return np.column_stack(
        (x, f, np.clip(x[:, (0, 4)], -2.0, 2.0) * pressure[:, None], r)
    )


def describe(m: Model | None):
    if m is None:
        return None
    return {
        "tick": int(m.tick),
        "counts": m.counts,
        "calibration": m.cal.tolist(),
        "prior": m.prior.tolist(),
        "fill_sha256": fingerprint(m.fill),
        "hit_sha256": fingerprint(m.hit),
    }


def rolling(z: dict, start: int, stop: int, progress=None):
    t = z["tick"]
    ids = z["asset"]
    if (
        not len(t)
        or stop <= start
        or (stop - start) % DAY
        or np.any(t % STEP)
        or np.any(ids < 0)
        or np.any(ids >= 10000)
        or np.any(t < start - TRAIN)
        or np.any(t >= stop)
        or np.any(np.diff(t * 10000 + ids) <= 0)
    ):
        raise ValueError("invalid decision rows")
    x = design(z)
    inputs = {k: z[k] for k in ("tick", "fill", "event", "net")}
    i = int(np.searchsorted(t, start))
    scores = {k: v[i:] for k, v in z.items()}
    scores["refit"] = np.full(len(t) - i, -1, dtype=np.int64)
    records = []
    for d in range(start, stop, DAY):
        if progress:
            progress(d)
        record = {"day": stamp(d), "tick": d, "intervals": [list(a) for a in split(d)]}
        # Suppress all outcomes at or after this cutoff before handing
        # anything to the learner, including the 12-hour right gap.
        lo, hi = np.searchsorted(t, [d - TRAIN, d - LIFE])
        known = {k: v[lo:hi] for k, v in inputs.items()}
        for name, cols in METHODS.items():
            prefix = "" if name == "main" else name + "_"
            m = fit({**known, "x": x[lo:hi, :cols]}, d)
            record[name] = describe(m)
            for when in range(d, d + DAY, STEP):
                a, b = np.searchsorted(t, [when, when + STEP])
                pred = assess(m, x[a:b, :cols], z["limit"][a:b], when)
                scores["refit"][a - i : b - i] = d
                for k, values in pred.items():
                    field = prefix + k
                    if field not in scores:
                        scores[field] = np.empty(len(t) - i, dtype=values.dtype)
                    scores[field][a - i : b - i] = values
        records.append(record)
    require(
        np.array_equal(scores["refit"], start + (scores["tick"] - start) // DAY * DAY),
        "incorrect daily cutoff",
    )
    return scores, records


def inputs_for_study(
    previous: Path, folder: Path, receipt: str, rates: Path, digest: str, series: str
):
    _, start, stop = calendar(series)
    raw = _read(_file(_root(folder, "receipt.json")), 5000)
    require(sha(raw) == receipt, "different path receipt")
    doc = json.loads(raw, object_pairs_hook=_object)
    require(
        doc["series"] == series
        and doc["start"] == stamp(start)
        and doc["stop"] == stamp(stop),
        "invalid path calendar",
    )
    path = _file(_root(folder, "outcomes.npz"))
    require(file_hash(path) == doc["sha256"], "modified future labels")
    src = read_data(previous, doc["source"], series, FACTORS)
    z = hydrate(src, unpack(path), stop)
    require(doc["rows"] == len(z["tick"]), "incomplete sample")
    rates_table = load(rates, digest, tuple(active()))
    z["rates"] = available(rates_table, z["tick"], z["asset"])
    sources = {
        "series": series,
        "previous": doc["source"],
        "receipt_sha256": receipt,
        "outcomes": doc["sha256"],
        "rates_sha256": digest,
        "funding_days": rates_table.usable,
        "incomplete_days": rates_table.incomplete,
        "matched_events": rates_table.events,
        "unused_events": rates_table.skipped,
        "version": "LightGBM 4.6.0",
        "iterations": 60,
    }
    return z, sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=("D", "T"))
    p.add_argument("previous", type=Path)
    p.add_argument("paths", type=Path)
    p.add_argument("receipt")
    p.add_argument("rates", type=Path)
    p.add_argument("digest")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = _root(a.output.parent, a.output.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use fresh forecast path")
    z, info = inputs_for_study(
        a.previous, a.paths, a.receipt, a.rates, a.digest, a.series
    )
    _, start, stop = calendar(a.series)
    data, models = rolling(
        z, start, stop, progress=lambda t: print(a.series, stamp(t), flush=True)
    )
    out.mkdir(exist_ok=True, parents=True)
    _save(out / "models.json", models)
    _save(out / "sources.json", info)
    safe_npz(
        out / "forecasts.npz",
        **data,
        names=np.array(tuple(active()), dtype=str),
        factors=np.asarray(FACTOR_NAMES, dtype=str),
        flow_fields=np.asarray(FLOW, dtype=str),
        funding_fields=np.asarray(FIELDS, dtype=str),
    )
    stats = {
        "sha256": {k: file_hash(out / k) for k in PINS},
        "rows": len(data["tick"]),
        "series": a.series,
        "start": stamp(start),
        "stop": stamp(stop),
    }
    _save(out / "record.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
