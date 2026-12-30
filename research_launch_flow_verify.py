"""Independent V22 refit and time-alignment test using the archived samples.

Use the original SHA values from the published integrity manifest. ML weights
are solved by augmented least squares rather than the replay's normal equations.
Cash and individual price-path audits are separate.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_verify import TABLES, close, require, solve, weighted
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_flow_history import archived, calendar
from research_launch_flow_tape import load
from research_launch_holdout_data import _file
from research_launch_okx_source import MAX_PACKED, RANGES, active, decode, sha
from research_launch_panel import read_npz

SIX = 72
LIFE = 144
FIELDS = (
    "old",
    "recent",
    "conditional",
    "expected",
    "floor",
    "score",
    "up",
    "low",
    "median",
    "high",
    "p_fill",
    "p_win",
    "prior_up",
    "prior_fill",
    "prior_win",
)


def window(a: np.ndarray, r: int):
    if r < 73 or r > len(a):
        raise ValueError("invalid tape position")
    f = []
    for i in (0, 1):
        b = a[r - 73 : r - 1, i]
        if not np.isfinite(b).all():
            return np.full(6, np.nan)
        long = b.sum(0)
        short = b[-6:].sum(0)
        if min(short[0], long[0], short[3]) <= 0:
            return np.full(6, np.nan)
        f.extend(
            [
                2 * short[1] / short[0] - 1,
                2 * long[1] / long[0] - 1,
                2 * short[4] / short[3] - 1,
            ]
        )
    return np.array(f)


def audit_tape(series: str, history: Path, root: Path, pin: str, train: dict, z: dict):
    first, _, stop = calendar(series)
    signed = load(root, pin)
    i = first - signed.first
    data = signed.rows[i : i + (stop - first)].copy()
    require(i >= 0 and len(data) == stop - first, "incomplete tape")
    check = np.full((len(data), 2, 6), np.nan)
    segments = ("A", "B", "O") if series == "D" else ("T7", "T8", "T9")
    for block in segments:
        path, receipts, _ = archived(history, block)
        for col, coin in enumerate(("BTC", "ETH")):
            item = active()[coin]
            packet = _read(_file(_root(path, "5m-" + item.symbol + ".gz")), MAX_PACKED)
            slots, quotes, meta = decode(item, packet, block)
            require(meta == receipts[item.symbol], "unexpected historical packet")
            times = slots + RANGES[block][0] - first
            require(np.isnan(check[times, col]).all(), "overlapping public packets")
            check[times, col] = quotes[:, :6]
    ok = np.asarray(np.isfinite(data).all(2) & np.isfinite(check).all(2), dtype=bool)
    ref = check[ok]
    actual = data[ok, :6]
    ok[ok] = (
        np.abs(ref - actual) <= np.spacing(np.maximum(abs(ref), abs(actual))) * 8
    ).all(1)
    data[~ok] = np.nan
    good = bad = 0
    for table in (train, z):
        tt = table["tick"]
        counts = np.r_[0, 1 + np.flatnonzero(np.diff(tt)), len(tt)]
        for left, right in pairwise(counts):
            if right == left:
                continue
            r = int(tt[left]) - first
            f = window(data[:, :, 5:], r)
            close(
                table["flow"][left:right],
                np.tile(f, (right - left, 1)),
                "signed rolling window",
            )
            if np.isfinite(f).all():
                good += right - left
            else:
                bad += right - left
    return {
        "verified": int(good),
        "excluded": int(bad),
        "market_bars": int(ok.sum()),
        "unavailable": int((~ok).sum()),
    }


def features(table: dict, signed: bool):
    x = table["x"]
    if not signed:
        return x
    y = table["flow"]
    pressure = y[:, (0, 3)].mean(axis=1)
    return np.column_stack(
        (x, y, np.clip(x[:, 0], -2, 2) * pressure, np.clip(x[:, 4], -2, 2) * pressure)
    )


def part(source: dict, a: int, b: int, signed: bool):
    i, j = np.searchsorted(source["tick"], [a, b])
    portion = {k: v[i:j] for k, v in source.items()}
    f = features(portion, signed)
    y = np.column_stack(
        (
            portion["net"],
            portion["change"],
            portion["change"] > 0,
            portion["fill"],
            portion["net"] > 0,
        )
    )
    keep = np.isfinite(y).all(1) & np.isfinite(f).all(1)
    return portion["tick"][keep], f[keep], y[keep]


def derive(block):
    t, x, y = block
    paid = y[:, 3] == 1
    regular = y[:, 1:4].copy()
    regular[:, 0] = np.clip(regular[:, 0], -0.10, 0.10)
    cond = solve(t[paid], x[paid], y[paid][:, (0, 4)])
    prior = np.r_[weighted(t) @ regular[:, 1:], weighted(t[paid]) @ y[paid, 4]]
    return np.column_stack((cond[:, 0], solve(t, x, regular), cond[:, 1])), prior


def correct(block, coefficients):
    t, x, y = block
    errors = y - (coefficients[0] + x @ coefficients[1:])
    paid = y[:, 3] == 1
    clock = weighted(t)
    shift = clock @ errors
    shift[4] = weighted(t[paid]) @ errors[paid, 4]
    _, starts, counts = np.unique(t, return_counts=True, return_index=True)
    expected = coefficients[0, 0] + x @ coefficients[1:, 0]
    bias = []
    for pos, n in zip(starts, counts, strict=True):
        order = (
            np.argsort(-expected[pos : pos + n], kind="stable")[: int(np.ceil(n / 10))]
            + pos
        )
        trading = order[paid[order]]
        if len(trading):
            bias.append(float(errors[trading, 0].mean()))
    if not bias:
        return None
    shift[0] = sum(bias) / len(bias)
    o = np.argsort(errors[:, 1], kind="stable")
    q = errors[o[np.searchsorted(np.cumsum(clock[o]), [0.1, 0.5, 0.9])], 1]
    return shift, q


def check_prediction(z: dict, c: int, d: int, signed: bool, model: dict | None):
    p = "" if signed else "plain_"
    cut = slice(c, d)
    valid = np.ones(d - c, bool) if model is not None else np.zeros(d - c, bool)
    if signed:
        valid &= np.isfinite(z["flow"][cut]).all(1)
    for k in FIELDS:
        require(np.isnan(z[p + k][cut][~valid]).all(), "forecast on missing input")
    for k in ("rank", "all_rank"):
        require(not z[p + k][cut][~valid].any(), "action on unavailable forecast")
    if model is None or not valid.any():
        return
    x = features({k: z[k][cut][valid] for k in ("x", "flow")}, signed)
    left, right = (w[0] + x @ w[1:] for w in model["coefficients"])
    raw = 0.5 * (left + right)
    v = raw + model["shift"]
    quant = np.maximum(-1.0, raw[:, 1, None] + model["residual"])
    prob = np.clip(v[:, 2:], 0, 1)
    floor = v[:, 0] - abs(left[:, 0] - right[:, 0]) / 2.0
    score = floor * np.minimum(100.0, z["limit"][cut][valid]) * prob[:, 1]
    expected = (
        left[:, 0],
        right[:, 0],
        v[:, 0],
        v[:, 0] * prob[:, 1],
        floor,
        score,
        prob[:, 0],
        *quant.T,
        prob[:, 1],
        prob[:, 2],
        *(np.full(len(x), a) for a in model["prior"]),
    )
    for name, value in zip(FIELDS, expected, strict=True):
        close(z[p + name][cut][valid], value, p + name)
    t = z["tick"][cut]
    for a, b in pairwise(np.r_[0, 1 + np.flatnonzero(np.diff(t)), len(t)]):
        if not valid[a:b].any():
            continue
        require(valid[a:b].all(), "partially signed cutoff")
        sl = slice(c + a, c + b)
        cash = z[p + "score"][sl]
        order = np.argsort(-cash, kind="stable")
        require(
            np.array_equal(z[p + "all_rank"][sl][order], np.arange(1, len(order) + 1)),
            "bad rank",
        )
        allowed = (np.arange(1, len(order) + 1)) * (cash[order] > 0)
        require(
            np.array_equal(z[p + "rank"][sl][order], allowed), "incorrect positive rank"
        )


def validate(train: dict, z: dict, models: dict, start: int, stop: int):
    data = {
        k: np.concatenate([train[k], z[k]])
        for k in ("tick", "asset", "x", "flow", "net", "change", "fill")
    }
    t = data["tick"]
    ids = data["asset"]
    require(
        np.all((t % 6) == 0)
        and np.all(np.diff(t * 10000 + ids) > 0)
        and np.all((ids >= 0) & (ids < 10000)),
        "unsorted or misaligned inputs",
    )
    require(
        np.all(train["tick"] >= start - 49 * LIFE)
        and np.all(train["tick"] < start)
        and np.all(z["tick"] >= start)
        and np.all(z["tick"] < stop),
        "incorrect time split",
    )
    require(np.isfinite(data["x"]).all(), "invalid market factors")
    require(
        (
            np.isnan(data["flow"]).all(1)
            | (np.isfinite(data["flow"]).all(1) & (np.abs(data["flow"]) <= 1).all(1))
        ).all(),
        "bad pressure factors",
    )
    flags = np.column_stack([np.isfinite(data[k]) for k in ("net", "change", "fill")])
    right = t + LIFE > stop
    require(
        not flags[right].any() and np.array_equal(flags.any(1), flags.all(1)),
        "premature or incomplete outcomes",
    )
    require(
        np.all(np.isin(data["fill"][flags[:, 0]], (0, 1)))
        and np.all(data["net"][data["fill"] == 0] == 0),
        "inconsistent fill record",
    )
    require(
        np.array_equal(models["tick"], np.arange(start, stop, SIX)),
        "incorrect model clock",
    )
    errors = []
    for j, tick in enumerate(models["tick"]):
        ranges = tick + np.asarray([[-49, -29], [-28, -8], [-7, -1]]) * LIFE
        require(np.array_equal(models["window"][j], ranges), "calibration overlap")
        c, d = np.searchsorted(z["tick"], [tick, tick + SIX])
        require((z["refit"][c:d] == tick).all(), "wrong forecast vintage")
        for signed in (False, True):
            p = "" if signed else "plain_"
            stats = {
                k: models[p + k][j]
                for k in ("coefficients", "counts", "shift", "residual", "prior")
            }
            blocks = [part(data, a, b, signed) for a, b in ranges]
            amounts = np.array(
                [
                    (len(t0), len(np.unique(t0)), int(y[:, 3].sum()))
                    for t0, x, y in blocks
                ]
            )
            trained = None
            if np.min(amounts[:, 2]) > 0:
                old, new, test = blocks
                a, b = derive(old), derive(new)
                co = np.stack([a[0], b[0]])
                adj = (
                    correct(test, stats["coefficients"].mean(0))
                    if np.isfinite(stats["coefficients"]).all()
                    else correct(test, co.mean(0))
                )
                if adj is not None:
                    close(co, stats["coefficients"], "independent fit")
                    close((a[1] + b[1]) * 0.5, stats["prior"], "prior")
                    close(adj[0], stats["shift"], "calibration")
                    close(adj[1], stats["residual"], "quantiles")
                    require(
                        np.array_equal(amounts, stats["counts"]),
                        "training sample counts",
                    )
                    errors.append(float(np.max(abs(co - stats["coefficients"]))))
                    trained = stats
            if trained is None:
                require(
                    np.isnan(stats["coefficients"]).all() and not stats["counts"].any(),
                    "untrained model",
                )
            check_prediction(z, c, d, signed, trained)
    return {
        "checked": len(z["tick"]),
        "warmup": len(train["tick"]),
        "right_edge": int(right.sum()),
        "weights": len(errors),
        "max_weight_error": max(errors, default=0.0),
    }


def unpack(p: Path):
    with ZipFile(_file(p)) as handle:
        if (
            len(handle.filelist) > 72
            or len(set(handle.namelist())) != len(handle.filelist)
            or sum(f.file_size for f in handle.filelist) > 400_000_000
        ):
            raise ValueError("unrecognized forecast archive")
    return read_npz(p)


def verify(folder: Path, history: Path, tape: Path, pin: str, tape_pin: str):
    raw = _read(_file(_root(folder, "summary.json")), 300_000)
    require(sha(raw) == pin, "modified summary")
    doc = json.loads(raw, object_pairs_hook=_object)
    require(
        doc["venue"] == "OKX spot"
        and doc["primary"] == "flow"
        and set(doc["sha256"]) == TABLES,
        "unexpected V22 manifest",
    )
    for k in TABLES:
        require(file_hash(_file(_root(folder, k))) == doc["sha256"][k], "modified " + k)
    source = json.loads(
        _read(_file(_root(folder, "sources.json")), 300000), object_pairs_hook=_object
    )
    require(source["tape"] == tape_pin, "changed tape version")
    _, start, end = calendar(doc["series"])
    require((stamp(start), stamp(end)) == (doc["first"], doc["stop"]), "account clock")
    train = unpack(folder / "training.npz")
    z = unpack(folder / "forecasts.npz")
    models = unpack(folder / "models.npz")
    require(
        tuple(train["names"]) == tuple(z["names"]) == tuple(active()),
        "invalid instrument index",
    )
    for data in (train, z):
        require(np.all(data["asset"] < len(data["names"])), "asset out of bounds")
    signed = audit_tape(doc["series"], history, tape, tape_pin, train, z)
    audit = validate(train, z, models, start, end)
    return {**audit, "signed": signed, "summary": pin, "series": doc["series"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("history", type=Path)
    p.add_argument("tape", type=Path)
    p.add_argument("summary")
    p.add_argument("tape_pin")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    result = verify(a.folder, a.history, a.tape, a.summary, a.tape_pin)
    if a.save:
        _save(_root(a.save.parent, a.save.name), result)
    print(result)


if __name__ == "__main__":
    main()
