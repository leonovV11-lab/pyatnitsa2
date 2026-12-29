"""Low-memory reconstruction of all V13 labels and independent scalar checks.

python research_launch_capacity_compact.py ROOT
A symbol group is an I/O unit only. The cross-section is left intact at ranking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import research_launch_check_capacity as scalar
from research_launch_capacity import flow, paths
from research_launch_horizon import CUT, TICKS
from research_launch_horizon_model import digest, get
from research_launch_model import identity
from research_launch_panel import WEEK, read_npz, safe_npz, weekfile
from research_launch_tail import write
from research_launch_tapes import windows

LENGTH = 12 + CUT + 9


def verify(a, b):
    if set(a) != set(b):
        raise ValueError("incomplete reconstruction")
    for k, v in a.items():
        same = (
            np.allclose(v, b[k], atol=1e-12, rtol=1e-12)
            if np.asarray(v).dtype.kind == "f"
            else np.array_equal(v, b[k])
        )
        if not same:
            raise ValueError("reconstruction differs: " + k)


def inspect(history, bars, ref, budget, liquidity, d):
    expected = []
    for j in range(len(ref)):
        item = scalar.attempt(bars[:, j], float(ref[j]), float(budget[j]))
        expected.append(
            [
                *scalar.flow(history, j),
                *(
                    item[k]
                    for k in ("entry_price", "entry_cap", "due", "net", "unfilled")
                ),
            ]
        )
    actual = np.column_stack(
        (
            liquidity,
            *(d[k] for k in ("entry_price", "entry_cap", "due", "net", "unfilled")),
        )
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    return float(np.max(np.abs(actual - expected)))


def calculate(root, rows, size=12):
    result = {
        w: {"week": x["week"], "keys": identity(x), "checked": 0, "max_error": 0.0}
        for w, x in rows.items()
    }
    names = next(iter(rows.values()))["names"]
    needed = {}
    for w, x in rows.items():
        np.testing.assert_array_equal(names, x["names"])
        needed[w] = set(x["asset"].tolist())
    union = sorted(set.union(*needed.values()))
    for left in range(0, len(union), size):
        batch = union[left : left + size]
        ids = {
            w: np.array([j for j in batch if j in keys], dtype=int)
            for w, keys in needed.items()
        }
        requests = [
            (str(names[j]), w * WEEK - 12, LENGTH)
            for w, sub in ids.items()
            for j in sub
        ]
        symbols = windows(root, requests, training=True)
        for w, x in rows.items():
            if not len(ids[w]):
                continue
            buf = np.stack(
                [symbols[str(names[j]), w * WEEK - 12, LENGTH] for j in ids[w]], axis=1
            )
            n = len(x["tick"])
            dest = result[w]
            members = np.isin(x["asset"], ids[w])
            for t in TICKS:
                ix = np.flatnonzero(members & (x["tick"] == t))
                if not len(ix):
                    continue
                pos = np.searchsorted(ids[w], x["asset"][ix])
                closed = buf[t : t + 12, pos]
                ref = x["reference"][ix]
                np.testing.assert_array_equal(closed[-1, :, 3], ref)
                q = closed[:, :, 5].sum(0)
                np.testing.assert_allclose(q, x["turnover"][ix], atol=1e-8, rtol=1e-12)
                budget = np.minimum(100.0, 0.001 * q)
                quality = flow(closed)
                future = buf[t + 12 :, pos]
                data = paths(future, ref, budget)
                err = inspect(closed, future, ref, budget, quality, data)
                dest["max_error"] = max(err, dest["max_error"])
                dest["checked"] += len(ix)
                for k, value in {**data, "flow": quality, "budget": budget}.items():
                    if k not in dest:
                        dest[k] = np.empty((n, *value.shape[1:]), dtype=value.dtype)
                    dest[k][ix] = value
        del symbols
    if any(result[w]["checked"] != len(rows[w]["tick"]) for w in rows):
        raise ValueError("missing verification")
    return result


def run(root: Path):
    base = root / "horizon12" / "panel"
    manifest = base / "manifest_-16_103.json"
    pins = json.loads(manifest.read_bytes())
    out = root / "capacity13" / "panel"
    out.mkdir(exist_ok=True, parents=True)
    complete = {}
    for start in range(-16, 103, 5):
        records = {}
        for w in range(start, min(start + 5, 103)):
            file = out / weekfile(w)
            receipt = file.with_suffix(".json")
            if receipt.exists():
                pin = json.loads(receipt.read_bytes())
                if (
                    digest(file) != pin["sha256"]
                    or pin["inputs"] != pins[file.name]["sha256"]
                    or pin["rows"] != pins[file.name]["rows"]
                ):
                    raise ValueError("stale or altered layer")
                complete[file.name] = pin
            else:
                records[w] = get(base, w, pins)
        if not records:
            continue
        for w, result in calculate(root, records).items():
            file = out / weekfile(w)
            count = result.pop("checked")
            error = result.pop("max_error")
            if file.exists():
                verify(result, read_npz(file))
            else:
                safe_npz(file, **result)
            record = {
                "sha256": digest(file),
                "rows": count,
                "inputs": pins[file.name]["sha256"],
                "checked": count,
                "max_error": error,
            }
            write(file.with_suffix(".json"), record)
            complete[file.name] = record
            print("verified", w, count, error, flush=True)
    if set(complete) != set(pins):
        raise ValueError("missing weeks")
    write(out / manifest.name, complete)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
