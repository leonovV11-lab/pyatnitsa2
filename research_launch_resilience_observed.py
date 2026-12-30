"""Rebuild the complete OKX opportunity set, before looking at any outcomes.

The first pass sees only trailing closed bars. A second, independent replay
assigns hypothetical outcomes, with missing and censored paths explicit.
No signal delivery, account API, connection or model selection here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research_launch_adaptive_features import FACTORS, HOUR, LIFE, LOOKBACK, STEP, view
from research_launch_adaptive_fit import TRAIN
from research_launch_adaptive_study import inputs, pack
from research_launch_adaptive_verify import require
from research_launch_barrier_paths import KEYS, measure
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_okx_source import active
from research_launch_panel import safe_npz
from research_launch_resilience_history import SERIES, calendar, panels

FILES = ("market.npz", "outcomes.npz", "cuts.csv", "sources.json")


def signals(a: np.ndarray, ids: np.ndarray, btc: int):
    if (
        a.ndim != 3
        or a.shape[0] != LOOKBACK
        or a.shape[2] != 7
        or not 0 <= btc < a.shape[1]
        or ids.dtype.kind not in "iu"
        or ids.ndim != 1
        or np.any(ids < 0)
        or np.any(ids >= a.shape[1])
        or not np.array_equal(ids, np.unique(ids))
    ):
        raise ValueError("invalid market selection")
    old = a[-1 - 6 * HOUR - STEP, :, 3]
    mid = a[-1 - STEP, :, 3]
    last = a[-1, :, 3]
    past = old[ids]
    recent = mid[ids]
    price = last[ids]
    count = len(ids)
    turn = a[-DAY:, :, 5][:, ids].reshape(DAY // STEP, STEP, count).sum(1)
    if (
        not all(np.isfinite(v).all() and (v > 0).all() for v in (past, recent, price))
        or not np.isfinite(turn).all()
        or (turn < 0).any()
    ):
        raise ValueError("bad historical quotes")
    usual = np.median(turn[:-1], axis=0) if count else np.empty(0)
    latest = turn[-1]
    down = int((recent < past).sum())
    up = int((price > recent).sum())
    broad = int(
        count > 0
        and down * 3 >= count * 2
        and up * 3 >= count * 2
        and old[btc] > mid[btc]
        and last[btc] > mid[btc]
    )
    ok = (price > recent) & (price < past) & (latest >= usual)
    strength = np.zeros(count)
    strength[ok] = np.sqrt(
        np.log(price[ok] / recent[ok]) * np.log(past[ok] / price[ok])
    )
    require(np.array_equal(ok, strength > 0), "degenerate change")
    candidates = np.flatnonzero(ok)
    top = candidates[np.argsort(-strength[ok], kind="stable")[:2]]
    rank = np.zeros(count, dtype=np.int16)
    rank[top] = np.arange(1, len(top) + 1)
    cls = np.where(rank > 0, 0, np.where(ok, 1, 2)) + 3 * broad
    features = {
        "regime": np.full(count, broad, dtype=np.int8),
        "group": cls.astype(np.int8),
        "past": past,
        "recent": recent,
        "turnover": latest,
        "usual": usual,
        "strength": strength,
        "local_rank": rank,
    }
    counts = {
        "down": down,
        "up": up,
        "regime": broad,
        "passed": len(candidates),
        "local_ranked": len(top),
    }
    return features, counts


def snapshot(t: int, names: tuple[str, ...], past: np.ndarray):
    q = view(t, names, past)
    row, info = signals(past, q.ids, names.index("BTC"))
    return {**inputs(q), **row}, {
        "tick": t,
        "msk": stamp(t),
        "listed": len(names),
        "seen": q.seen,
        "eligible": len(q.ids),
        **info,
    }


def capture(series: str, root: Path, progress=None):
    _, start, stop = calendar(series)
    names = tuple(active())
    rows = []
    cuts = []
    segments = []
    pins = {}
    cursor = start - TRAIN
    for p in panels(root, series):
        require(p.names == names and p.start == max(start, cursor), "market shift")
        segments.append(
            {"start": stamp(p.start), "stop": stamp(p.stop), "packets": p.packets}
        )
        for k, h in p.packets.items():
            require(pins.setdefault(k, h) == h, "packet changed")
        for t in range(cursor, p.stop, STEP):
            j = t - p.stop + len(p.raw)
            if progress and (t - start) % DAY == 0:
                progress(t)
            row, cut = snapshot(t, names, p.raw[j - LOOKBACK : j])
            rows.append(row)
            cuts.append({**cut, "edge": int(t + LIFE > stop)})
        cursor = p.stop
        del p
    require(
        cursor == stop and len(cuts) * STEP == stop - start + TRAIN, "partial market"
    )
    return pack(rows), cuts, {"series": series, "packets": pins, "segments": segments}


def observe(series: str, root: Path, dest: Path):
    out = _root(dest.parent, dest.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a fresh observation directory")
    _, start, stop = calendar(series)
    z, cuts, info = capture(
        series, root, lambda t: print("market", series, stamp(t), flush=True)
    )
    out.mkdir(exist_ok=True, parents=True)
    safe_npz(
        out / "market.npz",
        **z,
        names=np.asarray(tuple(active()), dtype=str),
        factors=np.asarray(FACTORS, dtype=str),
    )
    write_rows(out / "cuts.csv", cuts)
    _save(out / "sources.json", info)
    # No outcomes are passed to snapshot(). Keep only frozen prices, limits and keys.
    q = {k: z[k] for k in KEYS}
    del z

    def guarded():
        for p, segment in zip(panels(root, series), info["segments"], strict=True):
            require(
                segment
                == {
                    "start": stamp(p.start),
                    "stop": stamp(p.stop),
                    "packets": p.packets,
                },
                "different archive during observation",
            )
            yield p
            del p

    y = measure(
        start,
        stop,
        guarded(),
        q,
        lambda t, n: print("labels", series, stamp(t), n, flush=True),
    )
    safe_npz(out / "outcomes.npz", **y, tick=q["tick"], asset=q["asset"])
    doc = {
        "venue": "OKX spot",
        "series": series,
        "first": stamp(start),
        "stop": stamp(stop),
        "warm": stamp(start - TRAIN),
        "rows": len(q["tick"]),
        "eligible": int((q["tick"] >= start).sum()),
        "known": int(np.isfinite(y["net"]).sum()),
        "slices": len(cuts),
        "sha256": {k: file_hash(out / k) for k in FILES},
    }
    _save(out / "manifest.json", doc)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=SERIES)
    p.add_argument("history", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(observe(a.series, a.history, a.output))


if __name__ == "__main__":
    main()
