"""Independent cross-section and outcome reconstruction, including the warm-up.

The study's feature extractor, population object, path generator and fit are
deliberately not imported. The minute decoder and calendar are shared.
"""

from __future__ import annotations

from array import array
from collections import defaultdict
from collections.abc import Callable
from hashlib import sha256

import numpy as np

from research_crossspot_signals import DAY, END, EPOCH, MSK, START

IN = 1.0015 * 1.002
OUT = 0.9985 * 0.998
STATUS = ("inactive", "outside", "boundary", "time", "stop", "target", "writeoff")
LAST = (END - EPOCH) // 60
FIRST = (START - EPOCH) // 60 - 1


def reference_exit(bars: np.ndarray, begin: int, last: int) -> tuple[int, str, float]:
    """Recover a path from the first touch, including non-trading and missing minutes."""
    mid = float(bars[begin, 0])
    high = mid * IN * 1.004 / OUT
    low = mid * IN * 0.988 / OUT
    x = bars[begin : min(last, begin + 29)]
    active = (x[:, 4:7] > 0).all(axis=1)
    touches = np.flatnonzero(active & ((x[:, 2] <= low) | (x[:, 1] >= high)))
    cap = float("inf")
    reason = "time"
    due = begin + 30
    if len(touches):
        trigger = begin + int(touches[0])
        reason, cap = ("stop", low) if bars[trigger, 2] <= low else ("target", high)
        due = trigger + 2
    while due < last and np.isfinite(bars[due, 3]) and not (bars[due, 4:7] > 0).all():
        due += 1
    gaps = np.flatnonzero(~np.isfinite(bars[begin : min(due + 1, last), 3]))
    if len(gaps) or due >= last:
        return (begin + int(gaps[0]) if len(gaps) else last), "writeoff", 0.0
    return due, reason, min(float(bars[due, 0]), cap)


def reconstruct(
    bars: np.ndarray, k: int, last: int
) -> tuple[str, int, int, float, float]:
    i = k + 2
    if last - i <= 31:
        return "boundary", 0, 0, 0.0, 0.0
    if not (bars[i, 4:7] > 0).all():
        return "inactive", 0, 0, 0.0, 0.0
    mid = float(bars[i, 0])
    if abs(mid / float(bars[k, 3]) - 1) > 0.0025 + 1e-12:
        return "outside", 0, 0, 0.0, 0.0
    due, reason, sale = reference_exit(bars, i, last)
    return reason, EPOCH + 60 * i, EPOCH + 60 * due, mid, sale


def history(x: np.ndarray):
    """Independent indexing with explicit trailing windows ending at k-1."""
    if len(x) < 17:
        raise ValueError("incomplete clock")
    c = x[:, 3]
    valid = np.isfinite(c) & (c > 0)
    active = valid & (x[:, 4:7] > 0).all(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view
    volume = np.zeros(len(c))
    volume[16:] = windows(x[1:-1, 5], 15).sum(axis=1)
    ready = np.zeros(len(c), dtype=bool)
    ready[16:] = (
        windows(valid, 17).all(axis=1)
        & active[16:]
        & active[15:-1]
        & active[:-16]
        & (volume[16:] >= 20_000)
    )
    index = np.flatnonzero(ready)
    change = np.zeros(len(c))
    change[index] = c[index - 1] / c[index - 16] - 1
    return valid, ready, volume, change


def snapshot(names, load: Callable, inputs: dict, last: int):
    observed = np.zeros(last, dtype=np.int32)
    comparable = observed.copy()
    rising = observed.copy()
    total = np.zeros(last)
    for asset in sorted(names):
        raw = load(asset)
        if (
            sha256(np.ascontiguousarray(raw)).hexdigest()
            != inputs[asset]["grid_sha256"]
        ):
            raise ValueError("archive and asset inventory differ")
        valid, ready, _, change = history(raw[:last])
        observed += valid
        comparable += ready
        rising += change > 0
        total += np.minimum(0.05, np.maximum(-0.05, change))
        if int(valid[FIRST : last - 1].sum()) != int(inputs[asset]["observed"]) or int(
            ready[FIRST : last - 1].sum()
        ) != int(inputs[asset]["comparable"]):
            raise ValueError(f"asset coverage mismatch {asset}")
    return observed, comparable, rising, total


def record(r: dict, o: dict) -> list[float]:
    return (
        [
            float(r[k])
            for k in (
                "stamp",
                "group",
                "reference",
                "turnover",
                "change",
                "peers",
                "breadth",
                "taker",
                "bounce",
            )
        ]
        + [float(STATUS.index(o["status"]))]
        + [float(o[k] or 0) for k in ("entry_at", "exit_at", "raw_buy", "raw_sell")]
    )


def independently_score(bars, census, last):
    _, comparable, rising, total = census
    _, ready, turnover, change = history(bars[:last])
    index = np.flatnonzero(
        ready & (change < 0) & (comparable > 30) & (bars[:last, 6] >= 5)
    )
    index = index[index < last - 1]
    peers = (total[index] - np.maximum(-0.05, change[index])) / (comparable[index] - 1)
    breadth = rising[index] / (comparable[index] - 1)
    gap = peers - change[index]
    taker = bars[index, 8] / bars[index, 5]
    bounce = bars[index, 3] / bars[index - 1, 3] - 1
    chosen = np.flatnonzero((gap >= 0.005) & (taker >= 0.55) & (bounce >= 0.0005))
    for j in chosen:
        k = int(index[j])
        group = (
            4 * int(breadth[j] >= 0.5)
            + 2 * int(gap[j] >= 0.015)
            + int(taker[j] >= 0.70)
        )
        status, entry, exit_, mid, sell = reconstruct(bars, k, last)
        yield (
            EPOCH + (k + 1) * 60,
            group,
            bars[k, 3],
            turnover[k],
            change[k],
            peers[j],
            breadth[j],
            taker[j],
            bounce[j],
            STATUS.index(status),
            entry,
            exit_,
            mid,
            sell,
        )


def rebuild(
    names, load: Callable, inputs: dict, exports: dict[str, array], minutes: np.ndarray
):
    census = snapshot(names, load, inputs, LAST)
    if not np.array_equal(
        minutes, np.stack([c[FIRST : LAST - 1] for c in census[:3]], axis=1)
    ):
        raise ValueError("raw minute panel mismatch")
    samples: dict[tuple[int, int], list] = defaultdict(
        lambda: [0, 0.0, 0, 0, array("d")]
    )
    warmup = delayed = matched = 0
    crossing = [0] * 8
    for asset in sorted(names):
        raw = load(asset)
        expected = np.frombuffer(exports[asset], dtype=np.float64).reshape(-1, 14)
        rows = []
        for row in independently_score(raw, census, LAST):
            t, g = row[:2]
            if t >= START:
                rows.append(row)
            else:
                warmup += 1
            entry, exit_, mid, sale = row[-4:]
            if entry:
                known = exit_ + 60
                if t < START <= known:
                    crossing[g] += 1
                    delayed += 1
                d = (known + MSK) // DAY
                v = samples[d, g]
                net = sale * OUT / (mid * IN) - 1
                v[0] += 1
                v[1] += net
                v[2] += int(net > 0)
                v[3] += int(sale > mid)
                v[4].append(net)
        actual = np.asarray(rows, dtype=float).reshape(-1, 14)
        if actual.shape != expected.shape or len(rows) != int(inputs[asset]["ideas"]):
            raise ValueError(f"idea count differs {asset}")
        if not np.allclose(actual, expected, atol=1e-14, rtol=5e-13):
            raise ValueError(f"changed feature, minute or price {asset}")
        matched += len(rows)
    return samples, {
        "warmup_ideas": warmup,
        "matured_after_start": delayed,
        "boundary_by_group": crossing,
        "matched_paths": matched,
    }
