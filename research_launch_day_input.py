"""Seal monthly snapshots for offline daily research.

python research_launch_day_input.py I INPUT --cache ROOT --online
python research_launch_day_input.py I INPUT --check

ROOT is an optional local public-history cache. Without --online all
missing files fail. No training or financial comparisons in this stage.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import research_crossspot_data as spot
import research_launch_data as raw
from research_launch_day_features import FIELDS, Context, context
from research_launch_day_source import (
    DAY,
    INDEX_SHA,
    SERIES,
    STEP,
    WARM,
    Network,
    blocks,
    index,
    month,
    origin,
)
from research_launch_day_trade import (
    BASE,
    HEAVY,
    Costs,
    Route,
    at_most,
    execution,
    exit_rule,
)
from research_launch_holdout_data import _file
from research_launch_panel import safe_npz

META = ("tick", "indexed", "observed", "complete", "excluded", "illiquid", "eligible")
KEYS = (
    "guard",
    "quoted",
    "capacity",
    "status",
    "trigger",
    "reason",
    "prices",
    "volume",
    "high",
)
INFO = ("prices", "turnover", "features", "price_return", "closes", "id")
LIMIT = 420_000_000


def add(p: Context, future: np.ndarray):
    a = future[:, p.ids, :]
    out = {
        "meta": np.array([p.meta[k] for k in META], dtype=np.int64),
        "id": np.asarray([p.names[i] for i in p.ids], dtype=str),
        "prices": p.prices,
        "turnover": p.turnover,
        "features": p.features.astype(np.float32),
        "closes": a[:, :, 3].T.copy(),
        "price_return": a[-1, :, 3] / p.prices - 1,
    }
    for prefix, costs in (("base", BASE), ("stress", HEAVY)):
        route = execution(a, p.prices, costs)
        for k in KEYS:
            out[prefix + k] = getattr(route, k)
    return out


def digest(path):
    return raw._digest(spot._read(_file(path), 112_000_000))


def write_panel(path, items, names):
    if not items or _file(path).exists():
        raise ValueError("empty or existing input")
    columns = {
        k: np.concatenate([p[k] for p in items], axis=0)
        for k in items[0]
        if k != "meta"
    }
    ids = {s: i for i, s in enumerate(names)}
    columns["id"] = np.array([ids[s] for s in columns["id"]], np.int32)
    columns["names"] = np.array(names, dtype=str)
    columns["meta"] = np.vstack([p["meta"] for p in items])
    columns["offset"] = np.r_[0, np.cumsum(columns["meta"][:, -1])]
    size = sum(a.nbytes for a in columns.values())
    if size > 140_000_000 or shutil.disk_usage(path.parent).free < LIMIT + size:
        raise RuntimeError("insufficient disk for another panel")
    _file(path.with_suffix(".part"))
    safe_npz(path, **columns)
    return digest(path)


def read_panel(path, pin):
    if digest(path) != pin:
        raise ValueError("changed daily panel")
    keys = {"names", "meta", "offset", *INFO} | {
        p + k for p in ("base", "stress") for k in KEYS
    }
    with ZipFile(path) as z:
        if (
            set(z.namelist()) != {k + ".npy" for k in keys}
            or len(z.filelist) != len(keys)
            or sum(m.file_size for m in z.filelist) > 150_000_000
        ):
            raise ValueError("unexpected members")
    with np.load(path, allow_pickle=False) as data:
        a = {k: data[k] for k in keys}
    m = a["meta"]
    if (
        m.ndim != 2
        or m.shape[1] != len(META)
        or not 0 < len(m) <= 248
        or tuple(sorted(set(a["names"]))) != tuple(a["names"])
        or np.any(m < 0)
        or not np.array_equal(a["offset"], np.r_[0, np.cumsum(m[:, -1])])
        or not np.all(np.diff(m[:, 0]) == STEP)
    ):
        raise ValueError("bad daily block metadata")
    n = int(a["offset"][-1])
    for k in keys - {"names", "meta", "offset"}:
        expected = (n,)
        if k == "features":
            expected = (n, len(FIELDS))
        elif k == "closes":
            expected = (n, STEP)
        elif k.endswith(("prices", "volume")) and k != "prices":
            expected = (n, 6)
        if a[k].shape != expected:
            raise ValueError("bad dimension: " + k)
    return a


def _slice(x, i):
    if not 0 <= i < len(x["meta"]):
        raise ValueError("bad block offset")
    return slice(*x["offset"][i : i + 2])


def pre(x, i):
    sl = _slice(x, i)
    ids = x["id"][sl]
    meta = dict(zip(META, map(int, x["meta"][i]), strict=True))
    names = tuple(x["names"].tolist())
    if (
        meta["tick"] % STEP
        or len(ids) != meta["eligible"]
        or np.any(np.diff(ids) <= 0)
        or np.any((ids < 0) | (ids >= len(names)))
        or not np.isfinite(x["features"][sl]).all()
        or not (x["prices"][sl] > 0).all()
        or not (x["turnover"][sl] >= 20000).all()
    ):
        raise ValueError("bad history slice")
    return Context(
        meta["tick"],
        names,
        ids,
        x["prices"][sl],
        x["turnover"][sl],
        x["features"][sl].astype(float),
        meta,
    )


def post(x, i, p: Context, costs: Costs):
    sl = _slice(x, i)
    if (
        p.tick != x["meta"][i, 0]
        or not np.array_equal(p.ids, x["id"][sl])
        or not np.array_equal(p.prices, x["prices"][sl])
        or costs not in (BASE, HEAVY)
    ):
        raise ValueError("outcome does not match decision")
    prefix = "base" if costs == BASE else "stress"
    v = {k: x[prefix + k][sl] for k in KEYS}
    result = Route(
        costs=costs,
        reference=p.prices,
        buy=v["quoted"] * (1 + costs.impact),
        due=v["trigger"] + 1 + costs.lag,
        price_return=x["price_return"][sl],
        **v,
    )
    # No other future fields are needed for marking, including at missing bars.
    closes = x["closes"][sl].T
    return result, closes


def _save(p, doc):
    body = json.dumps(
        doc, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()
    if _file(p).exists():
        if spot._read(p, 4_000_000) != body:
            raise ValueError(f"overwriting {p.name} refused")
    else:
        with p.open("xb") as f:
            f.write(body)


def _root(root, key):
    path = root / key
    if path.drive.startswith("\\\\"):
        raise ValueError("local directory required")
    for parent in (*path.absolute().parents, path.absolute()):
        raw._safe(parent)
    return path


def inventory(root: Path, key: str):
    path = _root(root, key)
    doc = raw._read_json(_file(path / "panels.json"))
    spec = SERIES[key]
    if (
        doc.get("series") != key
        or doc.get("index") != INDEX_SHA
        or tuple(sorted(doc["panels"])) != spec.months
        or tuple(doc["fields"]) != FIELDS
        or doc["start"] != spec.start
        or doc["stop"] != spec.stop
    ):
        raise ValueError("invalid daily panel manifest")
    return doc


def stream(root: Path, key: str):
    spec = SERIES[key]
    doc = inventory(root, key)
    path = _root(root, key)
    next_tick = origin(spec.start) - WARM * DAY
    for m, info in doc["panels"].items():
        x = read_panel(path / (m + ".npz"), info["sha256"])
        if (
            next_tick != x["meta"][0, 0]
            or len(x["prices"]) != info["n"]
            or len(x["meta"]) != info["slots"]
        ):
            raise ValueError("wrong time, coverage or order")
        for i in range(len(x["meta"])):
            yield x, i
        next_tick += STEP * len(x["meta"])
    if next_tick != origin(spec.stop):
        raise ValueError("truncated coverage")


def check(root, key):
    src = index(key)
    doc = inventory(root, key)
    folder = _root(root, key)
    archives = rows = 0
    for m, items in src.items():
        f = _file(folder / (m + ".json"))
        proof = raw._read_json(f)
        if (
            set(proof) != {i.symbol for i in items}
            or raw._digest(spot._read(f, 4_000_000)) != doc["panels"][m]["proof"]
        ):
            raise ValueError("source proof mismatch")
        archives += len(proof)
        rows += sum(el["rows"] for el in proof.values())
    n = slots = 0
    for x, i in stream(root, key):
        p = pre(x, i)
        slots += 1
        n += len(p.ids)
        for k in (BASE, HEAVY):
            z, history = post(x, i, p, k)
            tick, why, _ = exit_rule(history, z.buy, k)
            valid = at_most(z.buy, z.reference * 1.005)
            if (
                np.any(z.due > STEP - 6)
                or np.any(z.due <= k.lag)
                or np.any(z.prices < 0)
                or np.any(z.volume < 0)
                or np.any((z.status == "ready") & ~valid)
                or np.any((z.status == "limit") & valid)
                or not np.array_equal(z.trigger, tick)
                or not np.array_equal(z.reason, why)
            ):
                raise ValueError("bad execution inputs")
    return {
        "key": key,
        "archives": archives,
        "rows": rows,
        "slices": slots,
        "candidates": n,
    }


def build(root: Path, key: str, cache: Path | None, online=False, workers=3):
    if workers not in (1, 2, 3, 4, 5, 6):
        raise ValueError("invalid workers")
    spec = SERIES[key]
    folder = _root(root, key)
    folder.mkdir(parents=True, exist_ok=True)
    universe = index(key)
    names = tuple(sorted({x.symbol for l in universe.values() for x in l}))
    network = Network(key) if online else None
    wanted = origin(spec.start) - WARM * DAY
    stop = origin(spec.stop)
    meta = {}
    tail = None
    for m, items in universe.items():
        out = folder / (m + ".npz")
        proof = folder / (m + ".json")
        checkpoint = folder / (m + ".done")
        if _file(checkpoint).exists():
            # Resume only sealed work. Read the immediately preceding month
            # again if its final 24 hours are required to bridge a gap.
            rec = raw._read_json(checkpoint)
            if (
                digest(out) != rec["sha256"]
                or raw._digest(spot._read(_file(proof), 4_000_000)) != rec["proof"]
            ):
                raise ValueError("modified checkpoint")
            meta[m] = rec
            wanted += rec["slots"] * STEP
            tail = None
            continue
        if _file(out).exists():
            raise ValueError("unsealed file " + m)

        def get(group):
            path = None
            if cache is not None:
                if key == "Q":
                    path = cache / "usdc18" / group
                elif key == "I" and group <= "2023-03":
                    path = cache / "holdout16" / "raw" / group
                else:
                    path = cache / "raw" / group
            record: dict = {}
            data = month(universe[group], path, network, workers, record)
            _save(folder / (group + ".json"), record[group])
            return data

        if meta and tail is None:
            a, ids, candles = get(next(reversed(meta)))
            tail = (a + len(candles) - DAY, ids, candles[-DAY:].copy())
            del candles
        print("reading", key, m, len(items), flush=True)
        t0, symbols, g = get(m)
        until = min(stop, t0 + len(g))
        parts = [] if tail is None else [tail]
        parts.append((t0, symbols, g))
        batch = []
        for t, local, h, a in blocks(parts, wanted, until):
            batch.append(add(context(t, local, h), a))
        tail = (t0 + len(g) - DAY, symbols, g[-DAY:].copy())
        del a, h, parts, g
        sha = write_panel(out, batch, names)
        meta[m] = {
            "sha256": sha,
            "proof": raw._digest(spot._read(proof, 4_000_000)),
            "slots": len(batch),
            "n": sum(len(row["prices"]) for row in batch),
        }
        _save(checkpoint, meta[m])
        print(
            "sealed", key, m, len(batch), meta[m]["n"], out.stat().st_size, flush=True
        )
        wanted = until
        del batch
    if wanted != stop:
        raise ValueError("incomplete end of capture")
    _save(
        folder / "panels.json",
        {
            "series": key,
            "fields": FIELDS,
            "index": INDEX_SHA,
            "panels": meta,
            "start": spec.start,
            "stop": spec.stop,
        },
    )
    if network:
        print(
            "request attempts and byte ceiling",
            network.attempts,
            network.charged,
            flush=True,
        )
    return check(root, key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=tuple(SERIES))
    p.add_argument("root", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--workers", type=int, default=3)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--online", action="store_true")
    mode.add_argument("--check", action="store_true")
    o = p.parse_args()
    result = (
        check(o.root, o.series)
        if o.check
        else build(o.root, o.series, o.cache, o.online, o.workers)
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
