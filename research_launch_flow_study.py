"""Continuous, public OKX historical portfolios. This executable is offline.

Each slice uses an identical set of past candles for two models. The primary
one also requires the delayed BTC/ETH tape. Only the portfolio step and
mature labels touch the corresponding outcomes, strictly after each cutoff.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_launch_adaptive_book import Book
from research_launch_adaptive_data import WARM_COUNT
from research_launch_adaptive_features import FACTORS, LIFE, LOOKBACK, STEP, View, view
from research_launch_adaptive_fit import REFIT, TRAIN, split
from research_launch_adaptive_label import observe
from research_launch_adaptive_study import (
    LABELS,
    group,
    inputs,
    labels,
    mean,
    pack,
    performance,
)
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_flow_fit import OUTPUTS, PROJECTIONS, Layer, Model, estimate, fit
from research_launch_flow_history import Panel, calendar, panels
from research_launch_flow_tape import FLOW, Tape, align, exposure, load
from research_launch_okx_book import AMOUNT
from research_launch_okx_fills import Grid
from research_launch_panel import safe_npz

ARMS = {"flow": "adaptive", "plain": "adaptive", "rank": "rank", "stress": "stress"}


@dataclass
class Study:
    start: int
    stop: int
    names: tuple[str, ...]
    scores: dict
    train: dict
    model: dict
    cuts: list[dict]
    books: dict[str, Book]
    records: dict


def snapshot(m: Model | None, extra: int):
    f = len(FACTORS) + extra + 1
    return {
        "coefficients": m.weights if m else np.full((2, f, len(OUTPUTS)), np.nan),
        "shift": m.shift if m else np.full(len(OUTPUTS), np.nan),
        "residual": m.residual if m else np.full(3, np.nan),
        "prior": m.prior if m else np.full(3, np.nan),
        "counts": m.counts if m else np.zeros((3, 3), np.int64),
    }


def prefix(data: dict):
    return {"plain_" + k: v for k, v in data.items()}


def factors(q: View, f: np.ndarray):
    return {**inputs(q), "flow": np.broadcast_to(f, (len(q.ids), 6)).copy()}


def run(start: int, stop: int, segments: Iterable[Panel], tape: Tape, progress=None):
    if start >= stop or (stop - start) % DAY or WARM_COUNT < TRAIN + LOOKBACK:
        raise ValueError("bad experiment dates")
    books: dict[str, Book] = {}
    names: tuple[str, ...] = ()
    grids: tuple[Grid, ...] = ()
    pending: dict[int, tuple[View, np.ndarray]] = {}
    learned: dict[int, Layer] = {}
    training = []
    rows: dict[int, dict] = {}
    models = []
    cuts = []
    segments_seen = []
    sequence = start
    left = start - TRAIN
    refit = start
    flow = plain = None
    for panel in segments:
        if (
            panel.start != sequence
            or not panel.start < panel.stop <= stop
            or (panel.stop - panel.start) % DAY
            or panel.raw.shape
            != (WARM_COUNT + panel.stop - panel.start, len(panel.names), 7)
        ):
            raise ValueError("inconsistent market segment")
        if not books:
            names, grids = panel.names, panel.grids
            books = {
                k: Book(policy, names, grids, start, stop) for k, policy in ARMS.items()
            }
        if (names, grids) != (panel.names, panel.grids):
            raise ValueError("changed instrument terms")
        warm = panel.start - WARM_COUNT
        aligned, check = align(tape, panel, initial=panel.start == start)
        offset = 0 if panel.start == start else WARM_COUNT
        segments_seen.append(
            {
                "start": stamp(panel.start),
                "stop": stamp(panel.stop),
                "checked_from": stamp(warm + offset),
                "packets": panel.packets,
                "tape": check,
                "rows": int(np.isfinite(panel.raw[offset:, :, 3]).sum()),
                "inactive": int((panel.raw[offset:, :, 6] == 0).sum()),
            }
        )
        # Use the subsequent panel for an internal boundary. Only the final
        # panel may mature the last full path at the experiment stop.
        for t in range(left, panel.stop + int(panel.stop == stop), STEP):
            r = t - warm
            old = pending.pop(t - LIFE, None)
            if old is not None:
                prev, f = old
                result = observe(prev, grids, panel.raw[r - LIFE : r], t)
                learned[prev.tick] = Layer(result, f)
                if prev.tick >= start:
                    rows[prev.tick].update(labels(result))
                else:
                    training.append({**factors(prev, f), **labels(result)})
            if t == stop:
                break
            q = view(t, names, panel.raw[r - LOOKBACK : r])
            f = exposure(aligned, r)
            pending[t] = q, f
            if t < start:
                continue
            if (t - start) % REFIT == 0:
                for k in list(learned):
                    if k < t - TRAIN:
                        del learned[k]
                refit = t
                flow = fit(t, learned, True)
                plain = fit(t, learned, False)
                models.append(
                    {
                        "tick": t,
                        "window": np.array(
                            [(h.start, h.stop) for h in split(t)], dtype=np.int64
                        ),
                        **snapshot(flow, len(FLOW)),
                        **prefix(snapshot(plain, 0)),
                    }
                )
            if progress and (t - start) % DAY == 0:
                progress(t)
            pred = estimate(q, flow, f)
            control = estimate(q, plain, None)
            rows[t] = {
                **factors(q, f),
                **pred,
                **prefix(control),
                "refit": np.full(len(q.ids), refit, np.int64),
            }
            cuts.append(
                {
                    "tick": t,
                    "msk": stamp(t),
                    "listed": len(names),
                    "seen": q.seen,
                    "eligible": len(q.ids),
                    "breadth": q.breadth,
                    "refit": refit,
                    "tape_ok": int(np.isfinite(f).all()),
                    "fitted": int(flow is not None),
                    "plain_fitted": int(plain is not None),
                    "ranked": int((pred["rank"] > 0).sum()),
                    "plain_ranked": int((control["rank"] > 0).sum()),
                    "edge": int(t + LIFE > stop),
                }
            )
            for name, book in books.items():
                book.step(
                    q, control if name == "plain" else pred, panel.raw[r : r + STEP]
                )
        sequence = left = panel.stop
        del panel
    if (
        sequence != stop
        or len(cuts) * STEP != stop - start
        or len(training) * STEP != TRAIN
    ):
        raise ValueError("non-continuous experiment")
    for t, (q, _) in pending.items():
        if t + LIFE <= stop:
            raise ArithmeticError("full observation not closed")
        for field in LABELS:
            if field in ("trigger", "last", "trailing", "left"):
                rows[t][field] = np.full(len(q.ids), -1, dtype=np.int64)
            else:
                rows[t][field] = np.full(len(q.ids), np.nan)
    z = pack(list(rows.values()))
    if (
        np.isfinite(z["net"][z["tick"] + LIFE > stop]).any()
        or np.any(z["refit"] > z["tick"])
        or np.any(z["tick"] - z["refit"] >= REFIT)
        or len(z["tick"]) != sum(c["eligible"] for c in cuts)
    ):
        raise ArithmeticError("incorrect forecast clock")
    model = {k: np.stack([m[k] for m in models]) for k in models[0]}
    return Study(
        start,
        stop,
        names,
        z,
        pack(training),
        model,
        cuts,
        books,
        {"tape": tape.digest, "segments": segments_seen},
    )


def samples(z: dict, mask: np.ndarray, stop: int):
    data = group(z, mask, stop)
    valid = mask & np.isfinite(z["net"]) & np.isfinite(z["expected"])
    paid = valid & (z["fill"] == 1)
    win = z["net"][paid] > 0
    up = z["change"][valid] > 0
    data.update(
        {
            "conditional": mean(z["conditional"][paid]),
            "actual_conditional": mean(z["net"][paid]),
            "prior_brier": mean((z["prior_up"][valid] - up) ** 2),
            "fill_brier": mean((z["p_fill"][valid] - z["fill"][valid]) ** 2),
            "prior_fill_brier": mean((z["prior_fill"][valid] - z["fill"][valid]) ** 2),
            "prior_win_brier": mean((z["prior_win"][paid] - win) ** 2),
            "expected_mae": mean(abs(z["expected"][valid] - z["net"][valid])),
        }
    )
    return data


def quality(s: Study):
    z = s.scores
    plain = {**z, **{k: z["plain_" + k] for k in (*PROJECTIONS, "rank", "all_rank")}}
    both = np.isfinite(z["expected"]) & np.isfinite(plain["expected"])
    m = {
        "slices": len(s.cuts),
        "flow_gaps": sum(1 - c["tape_ok"] for c in s.cuts),
        "assets": len(np.unique(z["asset"])),
        "accounts": {
            name: performance(b, plain if name == "plain" else z)
            for name, b in s.books.items()
        },
    }
    for key, p in (("plain", plain), ("flow", z)):
        m[key] = {
            "all": samples(p, p["tick"] >= s.start, s.stop),
            "common": samples(p, both, s.stop),
            "selected": samples(p, p["rank"] > 0, s.stop),
            "leaders": samples(p, p["all_rank"] == 1, s.stop),
        }
    return m


def export(dest: Path, s: Study, series: str):
    out = _root(dest.parent, dest.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a fresh results directory")
    out.mkdir(parents=True, exist_ok=True)
    accounts = {n: b.summary() for n, b in s.books.items()}
    for label in ("orders", "fills", "exits", "deals", "days", "inventory"):
        rows = []
        for name, book in s.books.items():
            seq = book.inventory() if label == "inventory" else getattr(book, label)
            rows.extend({"policy": name, **r} for r in seq)
        write_rows(out / (label + ".csv"), rows, None if rows else ("policy",))
    write_rows(out / "cuts.csv", s.cuts)
    meta = {
        "names": np.asarray(s.names, dtype=str),
        "factors": np.asarray(FACTORS, dtype=str),
        "flow_fields": np.asarray(FLOW, dtype=str),
    }
    safe_npz(out / "forecasts.npz", **meta, **s.scores)
    safe_npz(out / "training.npz", **meta, **s.train)
    safe_npz(out / "models.npz", **s.model, columns=np.asarray(OUTPUTS, dtype=str))
    safe_npz(out / "equity.npz", **{n: np.asarray(b.curve) for n, b in s.books.items()})
    _save(out / "sources.json", s.records)
    doc = {
        "venue": "OKX spot",
        "first": stamp(s.start),
        "stop": stamp(s.stop),
        "start": AMOUNT,
        "series": series,
        "pairs": len(s.names),
        "primary": "flow",
        "quality": quality(s),
        "accounts": accounts,
        "sha256": {p.name: file_hash(p) for p in sorted(out.iterdir())},
    }
    _save(out / "summary.json", doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=["D", "T"])
    parser.add_argument("history", type=Path)
    parser.add_argument("tape", type=Path)
    parser.add_argument("digest")
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    _, start, stop = calendar(a.series)
    seq = panels(a.history, a.series)
    data = load(a.tape, a.digest)
    study = run(
        start, stop, seq, data, progress=lambda t: print(a.series, stamp(t), flush=True)
    )
    result = export(a.output, study, a.series)
    for name, q in result["accounts"].items():
        print(
            name, q["orders"], q["bought"], q["final"], q["hit"], q["best"], flush=True
        )


if __name__ == "__main__":
    main()
