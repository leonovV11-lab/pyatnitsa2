"""Build mutually ordered OKX feature panels and delayed, isolated outcomes.

One sealed panel per week of the registered calendars. All features are
calculated from the preceding candles. Training never opens the test panel.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_panel import safe_npz
from research_launch_response_target import HORIZON, TARGET, observations
from research_launch_universe_data import (
    day,
    label,
    read_json,
    read_seal,
    same_aggregation,
    symbols,
)
from research_launch_universe_features import (
    AFTER,
    BLOCK,
    DAY,
    HOUR,
    LOOKBACK,
    START,
    STOP,
    Tile,
    screen,
    tiles,
)

FEATURES = (
    "r5",
    "r15",
    "r1",
    "r6",
    "r24",
    "r168",
    "rebound5",
    "rebound15",
    "change6",
    "relative1",
    "relative6",
    "relative24",
    "breadth",
    "median6",
    "btc6",
    "btc_live",
    "location1",
    "location24",
    "above_low",
    "below_high",
    "range24",
    "volume1",
    "volume24",
    "surprise1",
    "last15_share",
    "last5_share",
    "activity",
    "sigma24",
    "sigma168",
    "sigma_last",
)
TEST_STOP = STOP + 182 * DAY
TRAIN = (START, START + 121 * DAY, START + 243 * DAY, STOP)
SOURCE = {"tick": "i8", "asset": "i4", "price": "f8", "hour": "f8", "X": "f4"}


def calendar(stage):
    if stage == "train":
        return TRAIN
    if stage == "test":
        return STOP, TEST_STOP
    raise ValueError("invalid calendar")


def placement(t):
    require(START - LOOKBACK <= t < TEST_STOP, "outside calendar")
    age, i = divmod(t - STOP + 5 * HOUR, DAY)
    return (
        ("next" if age > 0 else "year"),
        (date(2026, 7, 1) + timedelta(days=age)).isoformat(),
        i,
    )


def holdout(previous, latest, names):
    """Weekly streaming of test prices spanning two archive sources."""
    same_aggregation(previous[1], latest[1])
    lookup = {k: i for i, k in enumerate(names)}
    last = None
    for t in range(STOP, TEST_STOP, BLOCK):
        end = min(t + BLOCK, TEST_STOP)
        shape = (LOOKBACK + end - t + AFTER, len(names), 6)
        a = np.full(shape, np.nan)
        first = t - LOOKBACK
        clock = first
        if last is not None:
            a[: len(last)] = last
            clock += len(last)
            last = None
        while clock < min(TEST_STOP, end + AFTER):
            period, tag, j = placement(clock)
            root, m = latest if period == "next" else previous
            keys, bars = day(root, tag, m["sha256"][label(tag, period)], period)
            col = np.array([i for i, k in enumerate(keys) if k in lookup], int)
            dest = np.array([lookup[keys[i]] for i in col], int)
            take = min(DAY - j, min(TEST_STOP, end + AFTER) - clock)
            pos = clock - first
            a[pos : pos + take, dest] = bars[j : j + take, col]
            clock += take
        yield Tile(t, end, names, a)
        if end < TEST_STOP:
            last = a[-(LOOKBACK + AFTER) :].copy()
        del a


def matrix(z: dict, cut, h: np.ndarray, short: np.ndarray):
    ids = z["asset"]
    n = len(ids)
    if not n:
        return np.empty((0, len(FEATURES)), np.float32)
    close = h[:, ids, 0]
    price = close[-1]
    r1 = price / close[-2] - 1.0
    r6 = z["r6"]
    r24 = z["r24"]
    r168 = price / close[0] - 1.0
    r5 = price / short[-2, ids, 3] - 1.0
    r15 = price / short[-4, ids, 3] - 1.0
    lo = h[-24:, ids, 2].min(axis=0)
    hi = h[-24:, ids, 1].max(axis=0)
    returns = np.diff(np.log(close), axis=0)
    sigma = returns[-24:].std(axis=0)
    minutes = np.diff(np.log(short[:, ids, 3]), axis=0)
    ref = r6[ids == cut["btc"]]
    btc = float(ref[0]) if len(ref) else 0.0

    def expand(value):
        return np.full(n, value)

    values = (
        r5,
        r15,
        r1,
        r6,
        r24,
        r168,
        r5 - (r15 - r5) / 2,
        r15 - (r1 - r15) / 3,
        r6 - (r24 - r6) / 3,
        r1 - np.median(r1),
        r6 - np.median(r6),
        r24 - np.median(r24),
        expand(cut["rising"] / n),
        expand(cut["market6"]),
        expand(btc),
        expand(int(len(ref) > 0)),
        np.nan_to_num(z["location"], nan=0.5),
        np.divide(price - lo, hi - lo, out=expand(0.5), where=hi > lo),
        price / lo - 1,
        price / hi - 1,
        hi / lo - 1,
        np.log1p(z["hour"]),
        np.log1p(z["daily"]),
        np.log1p(z["ratio"]),
        short[-3:, ids, 5].sum(axis=0) / z["hour"],
        short[-1, ids, 5] / z["hour"],
        h[-24:, ids, 4].sum(axis=0) / DAY,
        sigma,
        returns.std(axis=0),
        minutes.std(axis=0),
    )
    require(len(values) == len(FEATURES), "changed feature order")
    return np.column_stack(values).astype(np.float32)


def inputs(tile: Tile, t: int):
    pos = tile._index(t)
    hourly = tile.hourly[pos // HOUR : pos // HOUR + 169]
    minute = tile.raw[LOOKBACK + pos - HOUR - 1 : LOOKBACK + pos]
    z, cut = screen(t, tile.names, hourly)
    return {k: z[k] for k in SOURCE if k != "X"} | {"X": matrix(z, cut, hourly, minute)}


def validate_packet(z, start, stop, size):
    require(set(z) == set(SOURCE) | set(TARGET), "foreign panel columns")
    t = z["tick"]
    i = z["asset"]
    n = len(t)
    for k, dtype in (SOURCE | TARGET).items():
        expected = (n, len(FEATURES)) if k == "X" else (n,)
        require(
            z[k].shape == expected and z[k].dtype == np.dtype(dtype),
            "wrong panel array " + k,
        )
    require(
        np.all((t >= start) & (t < stop) & (t % HOUR == 0) & (i >= 0) & (i < size))
        and np.all((t[1:] > t[:-1]) | ((t[1:] == t[:-1]) & (i[1:] > i[:-1])))
        and np.isfinite(z["X"]).all()
        and np.all(z["price"] > 0)
        and np.all(z["hour"] >= 20000),
        "unordered or invalid forecasts",
    )
    unresolved = z["reason"] == "censored"
    valid = ~unresolved
    require(
        np.all((z["fill"] == -1) == unresolved)
        and np.isin(z["fill"], (-1, 0, 1)).all()
        and np.all((z["final"] > 0) == (z["fill"] == 1)),
        "unexpected censoring",
    )
    for k in ("net", "spent", "proceeds"):
        require(
            np.isfinite(z[k][valid]).all() and np.isnan(z[k][unresolved]).all(),
            "invalid outcome",
        )


def pack(tile: Tile, stage: str, exact=False):
    edges = calendar(stage)
    require(edges[0] <= tile.start < tile.stop <= edges[-1], "mixed windows")
    rows = []
    for t in range(tile.start, tile.stop, HOUR):
        obs = inputs(tile, t)
        deadline = next(b for b in edges if b > t)
        j = LOOKBACK + t - tile.start
        path = tile.raw[j : j + min(deadline - t, HORIZON)]
        rows.append(obs | observations(t, obs, path, deadline, exact))
    z = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    validate_packet(z, tile.start, tile.stop, len(tile.names))
    return z


def panels(stage, path: Path, pin):
    doc = read_json(_root(path, "manifest.json"), pin)
    clock = calendar(stage)
    keys = {f"{j:03d}.npz": t for j, t in enumerate(range(clock[0], clock[-1], BLOCK))}
    require(
        doc["stage"] == stage
        and (doc["first_tick"], doc["stop_tick"]) == (clock[0], clock[-1])
        and set(doc["sha256"]) == set(keys)
        and list(FEATURES) == doc["features"],
        "bad panel inventory",
    )
    n = len(symbols(doc["names"]))
    for k, t in keys.items():
        p = _file(_root(path, k))
        require(
            p.stat().st_size < 128_000_000 and file_hash(p) == doc["sha256"][k],
            "changed panel",
        )
        z = unpack(p)
        validate_packet(z, t, min(clock[-1], t + BLOCK), n)
        boundary = np.searchsorted(clock, z["tick"], side="right")
        require(
            np.array_equal(
                z["reason"] == "censored",
                z["tick"] + HORIZON > np.asarray(clock)[boundary],
            ),
            "label boundary drift",
        )
        yield k, z
        del z


def generate(stage, source, names, tables, dest, exact=False):
    edges = calendar(stage)
    out = _root(dest.parent, dest.name)
    require(not out.exists() or not any(out.iterdir()), "use an empty destination")
    out.mkdir(exist_ok=True, parents=True)
    n = kept = buys = 0
    peak = 0
    hashes = {}
    current = edges[0]
    for j, tile in enumerate(tables):
        require(
            tile.start == current
            and tile.stop == min(current + BLOCK, edges[-1])
            and tile.names == names,
            "source order",
        )
        z = pack(tile, stage, exact)
        key = f"{j:03d}.npz"
        safe_npz(out / key, **z)
        hashes[key] = file_hash(out / key)
        n += len(z["tick"])
        kept += int((z["fill"] >= 0).sum())
        buys += int((z["fill"] == 1).sum())
        peak = max(
            peak, int(np.bincount((z["tick"] - current) // HOUR, minlength=1).max())
        )
        current = tile.stop
        print(j, stamp(current), n, kept, buys, flush=True)
        del z, tile
    require(current == edges[-1], "missing weeks")
    doc = {
        "stage": stage,
        "previous_sha256": source,
        "first_tick": edges[0],
        "stop_tick": edges[-1],
        "names": list(names),
        "features": list(FEATURES),
        "sha256": hashes,
        "rows": n,
        "settled": kept,
        "buys": buys,
        "max_simultaneous": peak,
    }
    if exact:
        doc["decimal_thresholds"] = True
    _save(out / "manifest.json", doc)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "test"))
    p.add_argument("year", type=Path)
    p.add_argument("year_sha")
    p.add_argument("dest", type=Path)
    p.add_argument("--next", type=Path)
    p.add_argument("--next-sha")
    p.add_argument("--decimal", action="store_true")
    a = p.parse_args()
    doc = read_seal(a.year, a.year_sha)
    names = tuple(doc["active"])
    pins = {"year": a.year_sha}
    if a.stage == "train":
        require(a.next is None and a.next_sha is None, "training has no test input")
        source = tiles(a.year, doc, START, STOP)
    else:
        if a.next is None or not a.next_sha:
            raise ValueError("missing test data")
        other = read_seal(a.next, a.next_sha, "next")
        names = tuple(sorted(set(names).union(other["active"])))
        pins["next"] = a.next_sha
        source = holdout((a.year, doc), (a.next, other), names)
    generate(a.stage, pins, names, source, a.dest, a.decimal)
    print(file_hash(a.dest / "manifest.json"))


if __name__ == "__main__":
    main()
