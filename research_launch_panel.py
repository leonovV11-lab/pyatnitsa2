"""Causal features and separately recorded labels from verified 5m spot files.

python research_launch_panel.py RAW PANEL --first -16 --stop 52
Only closed history is passed to snapshot. No fills are dropped on the
basis of future bars. Time is in 5-minute intervals from Monday 00:00 MSK.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import research_launch_data as raw
from research_launch_features import BASE, FLOW, PHASE, snapshot
from research_launch_paths import WINDOW, paths, targets

WEEK = 7 * 288
STEP = 48
LENGTH = WEEK * 2 - STEP + WINDOW
MSK = timezone(timedelta(hours=3))
START = datetime(2024, 12, 30, tzinfo=MSK)
COLUMNS = BASE + FLOW + PHASE


def start(w: int):
    return START + timedelta(weeks=int(w))


def monday(w: int):
    return start(w).date().isoformat()


def stamp(w: int, k: int):
    return (start(w) + timedelta(minutes=int(k) * 5)).isoformat(timespec="minutes")


def weekfile(w: int):
    return "week_" + str(int(w)) + ".npz"


def safe_npz(path: Path, **data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_symlink() or any(np.asarray(v).dtype.hasobject for v in data.values()):
        raise ValueError("Unsafe output or array type")
    tmp = path.with_suffix(".part")
    if tmp.is_symlink():
        raise ValueError("Unsafe temporary output")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def build_week(x: np.ndarray, ids: np.ndarray, names_count: int):
    if (
        x.shape != (LENGTH, len(ids), 9)
        or len(set(ids)) != len(ids)
        or np.any((ids < 0) | (ids >= names_count))
    ):
        raise ValueError(
            "Expected a full aligned week, its history and observation horizon"
        )
    coverage = np.zeros((WEEK // STEP, names_count), np.uint8)
    parts = []
    for j, tick in enumerate(range(0, WEEK, STEP)):
        t = WEEK + tick
        # The estimator cannot see the decision bar or the response window.
        history = x[t - WEEK : t].view()
        history.setflags(write=False)
        score = snapshot(history)
        market = score["market"]
        early = score["eligible"]
        late = market & (score["r4h"] > 0.0075 + 1e-14)
        status = np.isfinite(history[-1, :, 3]).astype(np.uint8)
        status[market] = 2
        status[early] = 3
        status[late] = 4
        coverage[j, ids] = status
        ref = history[-1, market, 3]
        signals = {
            "tick": np.full(len(ref), tick, dtype=np.int16),
            "asset": ids[market].astype(np.int16),
            "eligible": early[market],
            "late": late[market],
            "features": np.column_stack([score[c][market] for c in COLUMNS]),
            "turnover": history[-12:, market, 5].sum(axis=0),
            "reference": ref,
        }
        # Future labels do not influence the eligible mask, even on delistings.
        future = x[t : t + WINDOW, market]
        signals.update(targets(future, ref))
        signals.update(paths(future, ref))
        signals.update({"stress_" + k: v for k, v in paths(future, ref, lag=3).items()})
        parts.append(signals)
    return {
        "coverage": coverage,
        **{k: np.concatenate([a[k] for a in parts]) for k in parts[0]},
    }


def _validate(data, n):
    count = len(data["tick"])
    if (
        data["features"].shape != (count, len(COLUMNS))
        or not np.isfinite(data["features"]).all()
        or data["coverage"].shape != (42, n)
        or count != int(np.sum(data["coverage"] >= 2))
        or any(
            len(v) != count
            for k, v in data.items()
            if k not in ("coverage", "columns", "week", "names")
        )
        or not all(
            np.isfinite(data[k]).all()
            for k in ("net", "reference", "turnover", "stress_net")
        )
        or np.any(data["eligible"] & data["late"])
        or not np.array_equal(
            data["coverage"][data["tick"] // STEP, data["asset"]],
            2 + data["eligible"] + 2 * data["late"],
        )
    ):
        raise ValueError("Misaligned data or invalid observations")


def save_week(root: Path, w: int, names, ids: np.ndarray, x: np.ndarray, rows: dict):
    _validate(rows, len(names))
    if len(names) != len(set(names)) or np.any(np.diff(ids) <= 0):
        raise ValueError("Asset identifiers must be unique and sorted")
    name = weekfile(w)
    safe_npz(root / "mark" / name, ids=ids, marks=x[WEEK : WEEK * 2, :, 3], week=w)
    safe_npz(root / "panel" / name, week=w, names=names, columns=COLUMNS, **rows)


def load_week(root: Path, w: int):
    rows = read_npz(root / "panel" / weekfile(w))
    if int(rows["week"]) != w or tuple(rows["columns"]) != COLUMNS:
        raise ValueError("Mismatched model inputs")
    _validate(rows, len(rows["names"]))
    return rows


def mark_data(root: Path, w: int):
    d = read_npz(root / "mark" / weekfile(w))
    if (
        int(d["week"]) != w
        or not np.all(np.diff(d["ids"]) > 0)
        or d["marks"].shape != (WEEK, len(d["ids"]))
    ):
        raise ValueError("Mismatched weekly quotes")
    return d


class Archive:
    """Keep one calendar month in RAM. Read the adjacent fragment at transitions.

    A column for a future listing is all NaN before listing. Unsupported
    symbols cannot enter the cross-section or signal set at that time.
    """

    def __init__(self, root: Path):
        self.root = root
        self.inv, self.digest = raw._inventory(root)
        self.names = tuple(sorted(self.inv))
        self.members = {}
        self.loaded = None
        self.buf = None

    def _inventory(self, m):
        if m not in self.members:
            syms, pins = raw._catalog(self.root, m, self.inv, self.digest)
            chk = raw._read_json(self.root / m / "verification.json")
            h = hashlib.sha256(
                (self.root / m / "download.json").read_bytes()
            ).hexdigest()
            if (
                not chk["ok"]
                or tuple(chk["symbols"]) != syms
                or chk["download_sha256"] != h
                or chk["catalog_sha256"] != self.digest
                or chk["month"] != m
                or chk["unverified_files"]
            ):
                raise ValueError("Unverified or changed calendar month: " + m)
            self.members[m] = syms, pins
        return self.members[m]

    def _month(self, m):
        if self.loaded != m:
            self.buf = None
            self.loaded = None
            syms, pins = self._inventory(m)
            self.buf = np.full((raw._calendar(m)[1], len(syms), 9), np.nan)
            for col, s in enumerate(syms):
                k, x = raw._decode(self.root, s, m, pins[s])
                self.buf[k, col] = x
            self.loaded = m
        return self.buf

    def window(self, w, *, extra=0):
        if extra not in (0, 6):
            raise ValueError("expected immediate or 30-minute confirmation")
        left = int(start(w - 1).timestamp()) // 300
        last = left + LENGTH + extra
        months = sorted(
            {
                datetime.fromtimestamp(k * 300, UTC).strftime("%Y-%m")
                for k in (left, last - 1)
            }
        )
        symbols = sorted(set().union(*(self._inventory(m)[0] for m in months)))
        positions = {s: i for i, s in enumerate(symbols)}
        ids = np.array([self.names.index(s) for s in symbols], dtype=np.int32)
        out = np.full((LENGTH + extra, len(symbols), 9), np.nan)
        for m in months:
            first, n = raw._calendar(m)
            offset = first // 300 - left
            a, b = max(0, -offset), min(n, LENGTH + extra - offset)
            data = self._month(m)
            if data is None:
                raise ValueError("Missing monthly panel")
            for i, s in enumerate(self.members[m][0]):
                out[a + offset : b + offset, positions[s]] = data[a:b, i]
            del data
        return ids, out


def prepare(raw_root: Path, output: Path, first: int, stop: int):
    if not -16 <= first < stop <= 100:
        raise ValueError("outside preregistered quarters")
    archive = Archive(raw_root)
    for w in range(first, stop):
        ids, x = archive.window(w)
        data = build_week(x, ids, len(archive.names))
        save_week(output, w, archive.names, ids, x, data)
        print(
            monday(w),
            "liquid",
            len(data["tick"]),
            "candidates",
            int(data["eligible"].sum()),
            flush=True,
        )
        del x, data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    args = cli.parse_args()
    prepare(args.raw, args.output, args.first, args.stop)
