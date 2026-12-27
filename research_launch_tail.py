"""Append three out-of-time weeks without replacing the frozen feature archive.

December daily files and new feature snapshots live under BASE/extra.
The optional expanded pass is a separate diagnostic, not the primary universe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

import research_launch_context as ctx
import research_launch_data as raw
import research_launch_macro as macro
import research_launch_news as news
from research_launch_funding import load_events
from research_launch_learn import context_hash, read_context, run
from research_launch_model import training
from research_launch_panel import (
    LENGTH,
    STEP,
    WEEK,
    Archive,
    build_week,
    load_week,
    mark_data,
    read_npz,
    safe_npz,
    save_week,
    start,
    weekfile,
)
from research_launch_release import epoch, process
from research_launch_verify import audit_week
from research_launch_world import study

FIRST = 100
STOP = 103
HISTORY = training(FIRST - 5).start
DECEMBER = epoch("2026-12-01") // 300


def copy(source, dest):
    """Immutable lookup copies for the short range that is needed for training."""
    if source.is_symlink() or dest.is_symlink() or source.resolve() == dest.resolve():
        raise ValueError("expected distinct local files")
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True, parents=True)
        with source.open("rb") as src, dest.open("xb") as out:
            shutil.copyfileobj(src, out)
    if source.read_bytes() != dest.read_bytes():
        raise ValueError("different frozen input")


def require_equal(old, new):
    if set(old) != set(new):
        raise AssertionError("different shadow outputs")
    for key in old:
        if key != "context":
            np.testing.assert_array_equal(new[key], old[key])


def window(names, nov, dec, extra, offset, length):
    """Align by asset and time. Keep inactive columns absent, never at zero."""
    if (
        length <= 0
        or offset < -len(nov[1])
        or offset + length > len(dec[1])
        or len(names) != len(set(names))
        or (extra is not None and set(dec[0]) & set(extra[0]))
    ):
        raise ValueError("inconsistent window")
    maps = [(nov, -len(nov[1])), (dec, 0)]
    if extra is not None:
        maps.append((extra, 0))
    union = set()
    for (keys, grid), k in maps:
        if (
            grid.shape != (len(grid), len(keys), 9)
            or len(set(keys)) != len(keys)
            or (k == 0 and len(grid) != len(dec[1]))
        ):
            raise ValueError("misaligned quotes")
        if k < offset + length and k + len(grid) > offset:
            union.update(keys)
    if not union.issubset(names):
        raise ValueError("ticker outside dictionary")
    ids = np.array([i for i, k in enumerate(names) if k in union], np.int32)
    pos = {names[n]: j for j, n in enumerate(ids)}
    out = np.full((length, len(ids), 9), np.nan)
    for (keys, grid), k in maps:
        left, right = max(k, offset), min(k + len(grid), offset + length)
        if right <= left:
            continue
        if np.isinf(grid).any():
            raise ValueError("non-finite quote")
        for i, name in enumerate(keys):
            out[left - offset : right - offset, pos[name]] = grid[
                left - k : right - k, i
            ]
    return ids, out


def november(archive):
    month = "2026-11"
    tickers, pins = archive._inventory(month)
    n = raw._calendar(month)[1]
    size = DECEMBER - int(start(FIRST - 1).timestamp()) // 300
    block = np.full((size, len(tickers), 9), np.nan)
    for j, k in enumerate(tickers):
        slots, x = raw._decode(archive.root, k, month, pins[k])
        pos = slots - (n - size)
        use = pos >= 0
        block[pos[use], j] = x[use]
    return tickers, block


def write(path, d):
    path.write_text(
        json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def candles(v: Path, dest: Path, expanded: bool):
    from research_launch_daily import december, supplement

    origin = v / "study"
    archive = Archive(v / "raw")
    names = archive.names
    daily = v / "extra" / "daily"
    panel = dest / "study"
    for w in range(HISTORY, FIRST):
        file = Path("panel") / weekfile(w)
        copy(origin / file, panel / file)
    prev = november(archive)
    current = december(daily, names)
    more = supplement(daily) if expanded else None
    added = ()
    if more is not None:
        added = more[0]
        if set(added) & set(names):
            raise ValueError("supplement contains existing names")
        names = tuple(sorted((*names, *added)))
    checks = {}
    for w in range(FIRST, STOP):
        offset = int(start(w - 1).timestamp()) // 300 - DECEMBER
        ids, x = window(names, prev, current, more, offset, LENGTH)
        rows = build_week(x, ids, len(names))
        save_week(panel, w, names, ids, x, rows)
        stored = load_week(panel, w)
        marks = mark_data(panel, w)
        np.testing.assert_array_equal(marks["ids"], ids)
        np.testing.assert_array_equal(marks["marks"], x[WEEK : 2 * WEEK, :, 3])
        check = audit_week(w, stored, ids, x)
        checks[str(w)] = check
        print(check, flush=True)
        del x, rows, stored, marks
    write(dest / "audit.json", {"weekly": checks, "added": added, "total": len(names)})


def join(left, right):
    if left.keys() != right.keys():
        raise ValueError("new feature groups")
    return {k: np.concatenate((x, right[k])) for k, x in left.items()}


def previous(panel, names):
    rows = load_week(panel, FIRST - 1)
    cols = np.array([names.index(k) for k in rows["names"].tolist()])
    out = np.full((ctx.PER, len(names)), np.nan)
    out[rows["tick"] // STEP, cols[rows["asset"]]] = rows["reference"]
    return out


def supplement_context(v, m, panel):
    from research_launch_funding_tail import extend

    overlap = process(v, m)
    base = v / "extra"
    t, names, parts, refs, bg = ctx.universe(panel, FIRST, STOP)
    past = np.arange(int(start(FIRST - 1).timestamp()), int(t[0]), STEP * 300)
    if len(past) != ctx.PER:
        raise ValueError("bad boundary")
    all_times = np.r_[past, t]
    full_prices = np.vstack((previous(panel, names), refs))
    transactions = extend(load_events(m / "funding"), base / "funding")
    by_time, by_coin = ctx.derivatives(all_times, names, full_prices, transactions)
    rates = {k: y[ctx.PER :] for k, y in by_time.items()}
    _, network = ctx.common_tapes(m, t)
    index = read_npz(base / "series/index.npz")
    flows = read_npz(base / "series/funds.npz")
    network.update(ctx.etf(t, flows["days"], flows["x"]))
    surface = ctx.dvol(t, int(index["first"]), index["x"])
    _, old_mentions = news.build(v, past, names)
    events, mentions = news.build(
        base, t, names, macro_start_ms=1795824000000, macro_stop_ms=1797897600000
    )
    events.pop("fomc_released_24h")
    extra = news.gdelt(base, t)
    common = {
        "spot": bg,
        "rates": {**surface, **rates},
        "network": network,
        "macro": macro.build(base, t),
        "news": events,
        "gdelt": {k: x for k, x in extra.items() if not k.startswith("gpr_")},
        "gpr": {k: x for k, x in extra.items() if k.startswith("gpr_")},
    }
    individual = {"pay": by_coin, "mentions": join(old_mentions, mentions)}
    return t, names, parts, common, individual, overlap


def features(v: Path, m: Path, dest: Path):
    old = v / "context8"
    folder = dest / "context"
    parent_hash, pins = context_hash(old)
    previous_week = read_context(old, 99, pins)
    t, names, parts, common, individual, overlap = supplement_context(
        v, m, dest / "study"
    )
    schema = {k: list(x) for k, x in {**common, **individual}.items()}
    if schema != json.loads((old / "manifest.json").read_bytes())["columns"]:
        raise ValueError("different feature order or meaning")
    meta = {
        "prior": parent_hash,
        "columns": schema,
        "calendar": [int(t[0]), int(t[-1]), len(t)],
        "assets": len(names),
        "week_sha256": {},
        "sources": ctx.snapshot(v / "extra"),
        "overlap": overlap,
        "coverage": {},
    }
    for w in range(HISTORY, FIRST):
        name = weekfile(w)
        copy(old / name, folder / name)
        meta["week_sha256"][name] = pins[name]
    wide = {k: ctx.stack(block, t.shape) for k, block in common.items()}
    for k in ("rates", "network", "macro", "news"):
        wide["delay_" + k] = np.vstack((previous_week[k], wide[k][: -ctx.PER]))
    for w, key, ix, assets in parts:
        i = ctx.PER * (w - FIRST)
        here = {k: x[i : i + ctx.PER] for k, x in wide.items()}
        for label, items in individual.items():
            here[label] = ctx.gather(items, ix + ctx.PER, assets, 0)
            here["delay_" + label] = ctx.gather(items, ix + ctx.PER, assets, ctx.PER)
        for group, block in here.items():
            if group.startswith("delay_"):
                continue
            for label, n in zip(schema[group], np.isfinite(block).sum(0), strict=True):
                record = meta["coverage"].setdefault(group + "." + label, [0, 0])
                record[0] += int(n)
                record[1] += len(block)
        name = weekfile(w)
        safe_npz(folder / name, keys=key, week=w, **here)
        meta["week_sha256"][name] = hashlib.sha256(
            (folder / name).read_bytes()
        ).hexdigest()
    write(folder / "manifest.json", meta)
    print("Prepared extension", next(iter(parts))[0], overlap, flush=True)


def complete(v: Path, dest: Path):
    panel, folder, models = dest / "study", dest / "context", dest / "fit"
    run(panel, folder, models, FIRST, STOP)
    for w in range(FIRST - 5, FIRST):
        name = weekfile(w)
        require_equal(read_npz(v / "fit_b8" / name), read_npz(models / name))
    print("All five shadow outputs reproduced", flush=True)
    study(panel, folder, models, dest / "result", FIRST, STOP)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("all", "candles", "features", "complete"))
    parser.add_argument("v", type=Path)
    parser.add_argument("m", type=Path)
    parser.add_argument("--expanded", action="store_true")
    a = parser.parse_args()
    dest = a.v / ("expanded8" if a.expanded else "extra8")
    if a.action in ("all", "candles"):
        candles(a.v, dest, a.expanded)
    if a.action in ("all", "features"):
        features(a.v, a.m, dest)
    if a.action in ("all", "complete"):
        complete(a.v, dest)
