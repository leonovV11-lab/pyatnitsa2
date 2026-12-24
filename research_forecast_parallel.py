"""Independent batches over a common market snapshot. Workers never receive future bars."""

from __future__ import annotations

import multiprocessing
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from research_forecast_data import WEEK, Panel, past
from research_forecast_model import Model, condition, features, predict

_LOCAL: Model | None = None
Task = tuple[int, int, tuple[tuple[str, str], ...], np.ndarray, np.ndarray]


def _init(model: Model):
    global _LOCAL
    _LOCAL = model


def _worker(task: Task) -> tuple[list[dict], dict]:
    if _LOCAL is None:
        raise RuntimeError("Missing immutable model")
    return _compute(_LOCAL, task)


def _compute(model: Model, task: Task) -> tuple[list[dict], dict]:
    stamp, offset, keys, history, market = task
    pid = multiprocessing.current_process().pid
    t = time.perf_counter_ns()
    cpu = time.process_time_ns()
    names = tuple(s for v, s in keys)
    f = features(history, market)
    rows = predict(model, names, f)
    for j, ((venue, name), r) in enumerate(zip(keys, rows, strict=True)):
        assert name == r["symbol"]
        r.update(
            venue=venue,
            stamp=stamp,
            asof=stamp - 1,
            btc7_factor=float(market[0]),
            btc28_factor=float(market[1]),
            breadth=float(market[2]),
            dispersion=float(market[3]),
            momentum7=float(f.x[j, 1]) if f.complete[j] else None,
            trend28=float(f.x[j, 2]) if f.complete[j] else None,
            turnover_change=float(f.x[j, 3]) if f.complete[j] else None,
        )
    spent = time.process_time_ns() - cpu
    end = time.perf_counter_ns()
    return rows, {
        "pid": pid,
        "stamp": stamp,
        "begin_ns": t,
        "finish_ns": end,
        "cpu_ns": spent,
        "offset": offset,
        "rows": len(rows),
        "observed": int(f.observed.sum()),
        "venues": sorted({x[0] for x in keys}),
    }


def forecasts(
    panels: dict[str, Panel], model: Model, first: int, n: int, workers: int
) -> Iterator[tuple[list[dict], list[dict]]]:
    if (
        type(workers) is not int
        or not 1 <= workers <= 8
        or first < model.first
        or n < 1
        or "binance" not in panels
        or any(k != p.venue for k, p in panels.items())
    ):
        raise ValueError("Bad evaluation window, workers or panels")
    ordered = [panels[v] for v in sorted(panels)]
    keys = tuple((p.venue, s) for p in ordered for s in p.names)
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated asset")
    size = (
        len(keys)
        if workers == 1
        else max(1, (len(keys) + workers * 3 - 1) // (workers * 3))
    )
    pool = (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init,
            initargs=(model,),
        )
        if workers > 1
        else None
    )
    try:
        for stamp in range(first, first + n * WEEK, WEEK):
            main = panels["binance"]
            context = condition(past(main, stamp), main.names)
            history = np.concatenate([past(p, stamp) for p in ordered], axis=1)
            jobs = [
                (stamp, j, keys[j : j + size], history[:, j : j + size].copy(), context)
                for j in range(0, len(keys), size)
            ]
            batches = (
                pool.map(_worker, jobs)
                if pool
                else (_compute(model, job) for job in jobs)
            )
            rows = []
            timings = []
            for part, trace in batches:
                rows.extend(part)
                timings.append(trace)
            if tuple((r["venue"], r["symbol"]) for r in rows) != keys:
                raise ArithmeticError("Missing or reordered forecasts")
            yield rows, timings
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def select(
    rows: list[dict], venues: tuple[str, ...], slots: int
) -> set[tuple[str, str]]:
    """Rank only predictions. No subsequent price or simulated fill is consulted."""
    if not 1 <= slots <= 8 or len(set(venues)) != len(venues):
        raise ValueError("Invalid slot allocation")
    seen = set()
    ranked = []
    for row in rows:
        v, s = row["venue"], row["symbol"]
        if (v, s) in seen:
            raise ValueError("Duplicate forecast")
        seen.add((v, s))
        if v in venues and row["eligible"]:
            if not np.isfinite(row["rank"]):
                raise ValueError("Invalid ranking")
            ranked.append((-row["rank"], s, v))
    result = set()
    held = set()
    used = Counter()
    for _, s, v in sorted(ranked):
        if used[v] >= slots or s in held:
            continue
        result.add((v, s))
        held.add(s)
        used[v] += 1
    return result


def concurrency(trace: list[dict]) -> dict:
    """Sweep actual measured calculation intervals. Queues and process startup are excluded."""
    events = defaultdict(list)
    for item in trace:
        if item["begin_ns"] >= item["finish_ns"] or item["rows"] < item["observed"]:
            raise ValueError("Invalid worker timestamps")
        for kind, key in ((1, "begin_ns"), (-1, "finish_ns")):
            events[item["stamp"]].append(
                (item[key], kind, item["pid"], item["observed"])
            )
    peak = parallel = busy = overlap = simultaneous = 0
    for trials in events.values():
        active = {}
        last = 0
        both = False
        for t, kind, pid, n in sorted(trials):
            if active:
                busy += t - last
            if len(active) >= 2 and t > last:
                overlap += t - last
                both = True
            if kind == 1:
                if pid in active:
                    raise ValueError("Overlapping jobs for one process")
                active[pid] = n
            else:
                del active[pid]
            peak = max(peak, len(active))
            simultaneous = max(simultaneous, sum(active.values()))
            last = t
        parallel += int(both)
    return {
        "pids": sorted({i["pid"] for i in trace}),
        "peak_processes": peak,
        "parallel_weeks": parallel,
        "weeks": len(events),
        "batches": len(trace),
        "busy_ns": busy,
        "overlap_ns": overlap,
        "peak_observed_in_batches": simultaneous,
        "cpu_ns": sum(i["cpu_ns"] for i in trace),
    }
