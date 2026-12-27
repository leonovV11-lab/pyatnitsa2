"""Align historical research snapshots with four-hour decision times.

No HTTP or private configuration. Times are UTC epoch seconds. The caller
provides the source folders and the validated spot panel. FRED and news
snapshots are separate inputs and may not be redistributed with the code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np

from research_crossspot_data import _read
from research_launch_funding import COLUMNS as PAYMENT
from research_launch_funding import load_events, sample
from research_launch_model import groups, identity, inputs
from research_launch_panel import COLUMNS, STEP, load_week, safe_npz, start, weekfile

DAY = 86400
H = 3600
PER = 42
FIRST = -16
STOP = 100
INDEX = "72719754d5871e32cd8d782da6138c193474385e0d247e8ae1ca1dd998c56fdc"
FLOWS = "fa433dc222c9467e2c753c10242a8ea0a97921ff3d5455e752ed0caed097b9f8"
NETWORK = "43c8f5e5f4837f6ebbad25162660ac6265e4d76db93852a3429e18058f12d462"


def pinned(path, sha, limit):
    if path.is_symlink() or path.is_junction() or not 0 < path.stat().st_size <= limit:
        raise ValueError("invalid input path or size")
    data = _read(path, limit)
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("historical digest mismatch")
    return data


def asof(times, clock, values, age):
    """The latest known row, never skipping an explicit NA to reach backwards."""
    t, k, x = map(np.asarray, (times, clock, values))
    if (
        k.ndim != 1
        or t.ndim != 1
        or x.ndim != 1
        or k.shape != x.shape
        or age < 0
        or np.any(np.diff(k) <= 0)
        or np.any(np.diff(t) <= 0)
        or np.isinf(x).any()
        or k.dtype.kind != "i"
        or t.dtype.kind != "i"
    ):
        raise ValueError("invalid series, timing or order")
    out = np.full(len(t), np.nan)
    i = np.searchsorted(k, t, side="right") - 1
    if len(k):
        mask = (i >= 0) & (t - k[i] <= age)
        out[mask] = x[i[mask]]
    return out


def etf(t, dates, x):
    # The snapshot labels US session dates at 00:00 Moscow on the same
    # calendar date. Convert the date label to 00:00 UTC before the delay.
    if (
        x.shape != (len(dates), 2)
        or np.isinf(x).any()
        or np.any((dates + 3 * H) % DAY)
        or np.any(np.diff(dates) != DAY)
    ):
        raise ValueError("wrong flow calendar")
    out = {}
    for j, prefix in enumerate(("btc", "eth")):
        valid = np.isfinite(x[:, j])
        clock = dates[valid] + 3 * H + 3 * DAY
        v = x[valid, j]
        out[prefix + "_last"] = asof(t, clock, v, 5 * DAY - 1)
        # Five reported sessions, not a sum padded with weekend zeroes.
        sums = np.cumsum(np.r_[0.0, v])
        total = sums[5:] - sums[:-5]
        total[clock[4:] - clock[:-4] > 10 * DAY] = np.nan
        out[prefix + "_5"] = asof(t, clock[4:], total, 5 * DAY - 1)
    return out


def dvol(t, first, values):
    if (
        first % H
        or values.shape != (len(values), 2)
        or np.isinf(values).any()
        or (values <= 0).any()
    ):
        raise ValueError("invalid implied volatility")
    out = {}
    clock = first + (np.arange(len(values)) + 2) * H
    for i, prefix in enumerate(("btc", "eth")):
        x = values[:, i]
        out[prefix + "_iv"] = asof(t, clock, x, H - 1)
        for h in (24, 168):
            out[f"{prefix}_iv_chg{h}"] = asof(t, clock[h:], x[h:] - x[:-h], H - 1)
    out["iv_spread"] = out["eth_iv"] - out["btc_iv"]
    return out


def network(t, timestamps, values, label):
    # A value about day D is usable from 00 UTC on D+3. Do not equate a
    # missing day to zero or replace it by the previous observed day.
    clock = (timestamps // DAY + 3) * DAY
    out = {}
    x = asof(t, clock, values, DAY - 1)
    for lag in (1, 7):
        prev = asof(t - lag * DAY, clock, values, DAY - 1)
        valid = (x >= 0) & (prev > 0)
        change = np.full(len(t), np.nan)
        change[valid] = x[valid] / prev[valid] - 1
        out[f"{label}_{lag}"] = change
    return out


def common_tapes(m: Path, t):
    with np.load(
        BytesIO(pinned(m / "options/data/index.npz", INDEX, 500_000)),
        allow_pickle=False,
    ) as d:
        surface = dvol(t, int(d["first"]), d["x"])
    with np.load(
        BytesIO(pinned(m / "flows/data/funds.npz", FLOWS, 50_000)), allow_pickle=False
    ) as d:
        flows = etf(t, d["days"], d["x"])
    hashes = json.loads(pinned(m / "network/hashes.json", NETWORK, 50_000))
    for i, name in enumerate(("usd", "stable1", "stable2", "fees")):
        key = f"raw/stable-{i}.json" if i < 3 else "raw/fees.json"
        data = json.loads(pinned(m / "network" / key, hashes[key], 2_000_000))
        timestamps = np.array([int(x["date" if i < 3 else "timestamp"]) for x in data])
        values = np.array(
            [
                x["totalCirculating"].get("peggedUSD") if i < 3 else x["avgFees"]
                for x in data
            ],
            float,
        )
        if np.any(values < 0):
            raise ValueError("invalid supply or network fees")
        flows.update(network(t, timestamps, values, name))
    return surface, flows


def derivatives(times, names, refs, events):
    """Historical marks identify scale mismatches. They are not current quotes."""
    shape = (len(times), len(names))
    if refs.shape != shape or np.any(refs <= 0) or np.isinf(refs).any():
        raise ValueError("expected the last closed liquid spot price or NaN")
    indices = {name: i for i, name in enumerate(names)}
    if len(indices) != len(names):
        raise ValueError("non-unique spot tickers")
    cols = {k: np.full(shape, np.nan, np.float32) for k in PAYMENT if k != "mark"}
    cols["since_mark"] = np.full(shape, np.nan, np.float32)
    processed = set()
    for sym, ts, rates, marks in events:
        if sym in processed:
            raise ValueError("duplicate derivative identifier")
        processed.add(sym)
        j = indices.get(sym)
        if j is None or not len(ts):
            continue
        observed = sample(ts, rates, marks, times)
        price = observed[:, PAYMENT.index("mark")]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = refs[:, j] / price
        valid = (ratio >= 0.5) & (ratio <= 2) & (price > 0)
        for col in PAYMENT:
            if col != "mark":
                cols[col][valid, j] = observed[valid, PAYMENT.index(col)]
        cols["since_mark"][valid, j] = ratio[valid] - 1
    summary = {
        k: np.full(len(times), np.nan)
        for k in ("coverage", "negative", "median", "range80", "sum24")
    }
    for i in range(len(times)):
        valid = np.isfinite(refs[i]).sum()
        if valid == 0:
            continue
        values = cols["rate"][i]
        current = values[np.isfinite(values)]
        summary["coverage"][i] = len(current) / valid
        if len(current):
            summary["negative"][i] = (current < 0).mean()
            low, mid, high = np.quantile(current, [0.1, 0.5, 0.9])
            summary["median"][i] = mid
            summary["range80"][i] = high - low
        sums = cols["sum24"][i]
        if np.isfinite(sums).any():
            summary["sum24"][i] = np.nanmedian(sums)
    return summary, cols


def gather(values, where, ids, lag):
    """A lag selects the same ticker on its previous date, not its previous row."""
    if (
        lag < 0
        or np.any(where < 0)
        or np.any(ids < 0)
        or where.shape != ids.shape
        or not values
    ):
        raise ValueError("invalid join keys or lag")
    out = np.full((len(where), len(values)), np.nan, np.float32)
    past = where >= lag
    for j, x in enumerate(values.values()):
        if x.ndim != 2 or (where >= x.shape[0]).any() or (ids >= x.shape[1]).any():
            raise ValueError("wrong source dimensions")
        out[past, j] = x[where[past] - lag, ids[past]]
    return out


def spot(features, asset, names, t):
    """Context for one instant, before the pre-breakout filter."""
    r4 = features[:, COLUMNS.index("r4h")]
    r24 = features[:, COLUMNS.index("r24h")]
    q = np.quantile(r4, [0.1, 0.9])
    result = {
        "median_r1h": np.median(features[:, COLUMNS.index("r1h")]),
        "median_r4h": np.median(r4),
        "median_r24h": np.median(r24),
        "breadth": np.mean(r4 > 0),
        "dispersion": q[1] - q[0],
        "median_vol": np.median(features[:, COLUMNS.index("vol24h")]),
        "median_flow": np.median(features[:, COLUMNS.index("flow_1h")]),
        "n": float(len(asset)),
    }
    for name in ("BTC", "ETH"):
        idx = np.flatnonzero(asset == names.index(name + "USDT"))
        result[name.lower() + "_r4h"] = r4[idx[0]] if len(idx) else np.nan
        result[name.lower() + "_r24h"] = r24[idx[0]] if len(idx) else np.nan
    for label, span in (("hour", DAY), ("weekday", 7 * DAY)):
        theta = 2 * np.pi * (t % span) / span
        result[f"{label}_sine"] = np.sin(theta)
        result[f"{label}_cosine"] = np.cos(theta)
    return result


def shift(block, lag):
    if lag < 0:
        raise ValueError("no future shift")
    return {k: np.r_[np.full(lag, np.nan), x][: len(x)] for k, x in block.items()}


def stack(block, shape):
    if not block or any(x.shape != shape or np.isinf(x).any() for x in block.values()):
        raise ValueError("unexpected input dimensions or infinite features")
    return np.column_stack(list(block.values()))


def universe(panel, first=FIRST, stop=STOP):
    times = np.arange(
        int(start(first).timestamp()),
        int(start(stop).timestamp()),
        STEP * 300,
        dtype=np.int64,
    )
    syms = tuple(load_week(panel, first)["names"].tolist())
    pieces = []
    refs = np.full((len(times), len(syms)), np.nan)
    background = {}
    for w in range(first, stop):
        rows = load_week(panel, w)
        if syms != tuple(rows["names"]):
            raise ValueError("spot table changed")
        origin = PER * (w - first)
        for part in groups(rows["tick"]):
            k = origin + int(rows["tick"][part.start]) // STEP
            ids = rows["asset"][part]
            if len(ids) != len(np.unique(ids)) or np.any(np.isfinite(refs[k])):
                raise ValueError("duplicate ticker or instant")
            refs[k, ids] = rows["reference"][part]
            fields = spot(rows["features"][part], ids, syms, int(times[k]))
            if not background:
                background = {k2: np.full(len(times), np.nan) for k2 in fields}
            for field, value in fields.items():
                background[field][k] = value
        obs = inputs(rows)
        pieces.append((w, identity(obs), origin + obs["tick"] // STEP, obs["asset"]))
    print(
        "Spot history", len(times), len(syms), int(np.isfinite(refs).sum()), flush=True
    )
    return times, syms, pieces, refs, background


def snapshot(v):
    files = {
        "news_explore": (
            "events_4h.csv.gz",
            "okx_events.csv.gz",
            "bybit_events.csv.gz",
            "gdelt_4h.csv.gz",
            "gpr_4h.csv.gz",
            "gdelt_crypto.csv",
        ),
        "macro_explore": (
            "announced.csv",
            "releases.csv",
            "archived_headlines.csv",
            "ofr_lag_scenarios.csv",
        ),
        "world": ("charts.json",),
    }
    actual = {
        f"{k}/{f}": hashlib.sha256(_read(v / k / f, 1_000_000)).hexdigest()
        for k, items in files.items()
        for f in items
    }
    return actual


def prepare(panel: Path, v: Path, m: Path, dest: Path):
    """Materialize sparse by-asset and common forecasts inputs, never outcomes."""
    import research_launch_macro as macro
    import research_launch_news as news

    source = snapshot(v)
    times, names, pieces, refs, bg = universe(panel)
    surface, flows = common_tapes(m, times)
    rates, by_coin = derivatives(times, names, refs, load_events(m / "funding"))
    print("Matched payments", int(np.isfinite(by_coin["rate"]).sum()), flush=True)
    del refs
    events, mentions = news.build(v, times, names)
    # FOMC count is also available in the central bank feed. Enter it once.
    events.pop("fomc_released_24h")
    extra = news.gdelt(v, times)
    main = {
        "spot": bg,
        "rates": {**surface, **rates},
        "network": flows,
        "macro": macro.build(v, times),
        "news": events,
        "gdelt": {k: x for k, x in extra.items() if not k.startswith("gpr_")},
        "gpr": {k: x for k, x in extra.items() if k.startswith("gpr_")},
    }
    columns = {k: list(block) for k, block in main.items()}
    columns.update(pay=list(by_coin), mentions=list(mentions))
    wide = {k: stack(block, times.shape) for k, block in main.items()}
    for k in ("rates", "network", "macro", "news"):
        wide["delay_" + k] = stack(shift(main[k], PER), times.shape)
    if snapshot(v) != source:
        raise ValueError("changed input snapshots during join")
    meta = {
        "columns": columns,
        "sources": source,
        "calendar": [int(times[0]), int(times[-1]), len(times)],
        "assets": len(names),
        "coverage": {},
        "week_sha256": {},
    }
    for w, key, ix, asset in pieces:
        location = PER * (w - FIRST)
        here = {k: x[location : location + PER] for k, x in wide.items()}
        for k, individual in (("pay", by_coin), ("mentions", mentions)):
            here[k] = gather(individual, ix, asset, 0)
            here["delay_" + k] = gather(individual, ix, asset, PER)
        for k, x in here.items():
            if k.startswith("delay_"):
                continue
            for col, n in zip(columns[k], np.isfinite(x).sum(0), strict=True):
                item = meta["coverage"].setdefault(k + "." + col, [0, 0, 0, 0])
                item[0] += int(n)
                item[1] += len(x)
                if w >= 52:
                    item[2] += int(n)
                    item[3] += len(x)
        name = weekfile(w)
        safe_npz(dest / name, week=w, keys=key, **here)
        meta["week_sha256"][name] = hashlib.sha256(
            (dest / name).read_bytes()
        ).hexdigest()
    (dest / "manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf8",
        newline="\n",
    )
    print("Context", {k: len(v) for k, v in columns.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "auxiliary", "prior", "dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    prepare(a.panel, a.auxiliary, a.prior, a.dest)
