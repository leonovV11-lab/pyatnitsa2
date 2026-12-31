"""Counterfactual exit attribution with precommitted crossover and fixed time arms."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_input import _root
from research_launch_day_study import write_rows
from research_launch_reclaim_study import EXTRAS, decision_stream, inputs
from research_launch_response_target import HORIZON
from research_launch_strength_features import STEP
from research_launch_strength_study import DATES
from research_launch_strength_study import stream as raw_steps
from research_launch_timeout_pairs import COLUMNS, PAIRS, arms, compare, paired
from research_launch_universe_book import Book
from research_launch_universe_cash import TIMEOUT
from research_launch_universe_data import ACTIVE, read_seal
from research_launch_universe_features import DAY
from research_launch_universe_study import export

SERIES = ("year", "test", "recent", "past")


def blocks(first, stop, queue):
    """Each past-series signal day gets its previous day and up to 83 extra bars."""
    chunks: deque[np.ndarray] = deque()
    stream = iter(queue)
    clock = first - DAY
    for left in range(first, stop, DAY):
        need = min(stop, left + DAY + HORIZON - 1)
        while clock < need:
            tag, raw = next(stream, (None, None))
            if raw is None or tag != clock or len(raw) != STEP:
                raise ValueError("past source gap")
            chunks.append(raw)
            clock += STEP
        yield left, DAY, np.concatenate(list(chunks))[: need - left + DAY]
        for _ in range(DAY // STEP):
            chunks.popleft()
    require(clock == stop and next(stream, None) is None, "unexpected extra block")


def step(t, x, requests, idx, books):
    for q in requests:
        i = idx[q["symbol"]]
        for key in arms(q["kind"]):
            for name in (key, PAIRS[key]):
                books[name].request(t, i, q["reference"], q["hour"])
    for book in books.values():
        book.advance(t, x)


def observe(stop, t, x, idx, requests):
    result = []
    for d in requests:
        j = d["tick"] - t + DAY
        p = (
            x[j : j + HORIZON, idx[d["symbol"]]]
            if d["tick"] + HORIZON <= stop
            else None
        )
        result.extend(paired(d, p))
    return result


def simulate(path, series, names, start, stop, stream, pin, year_sha):
    out = _root(path.parent, path.name)
    require(
        series in SERIES and (not out.exists() or not any(out.iterdir())),
        "fresh output required",
    )
    out.mkdir(parents=True, exist_ok=True)
    books = {
        k: Book("timeout", k, names, start, stop, decimal_thresholds=True)
        for k in TIMEOUT
    }
    rows, q = decision_stream(
        out, names, start, stop, stream, books, series, step, observe
    )
    require(len(rows) == 2 * q["immediate"] + q["reclaim"], "missing pair")
    write_rows(out / "isolated.csv", rows, COLUMNS)
    q["paired"] = compare(rows)
    if year_sha is not None:
        q["year_sha256"] = year_sha
    return export(out, "timeout", pin, books, q, EXTRAS)


def run(series, root, pin, output, year, year_sha):
    if series == "past":
        doc = read_seal(root, pin, "past")
        require(
            doc.get("aggregation") == ACTIVE and year is None and year_sha is None,
            "expected active past archive only",
        )
        names = tuple(doc["active"])
        a, b = DATES["past"]
        data = blocks(a, b, raw_steps(root, doc, series, names, a - DAY, b))
    else:
        names, a, b, data = inputs(series, root, pin, year, year_sha, active_only=True)
    return simulate(output, series, names, a, b, data, pin, year_sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=SERIES)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("output", type=Path)
    p.add_argument("--year", type=Path)
    p.add_argument("--year-sha")
    doc = run(**vars(p.parse_args()))
    for k, v in doc["accounts"].items():
        print(k, v["bought"], v["won"], v["final"], v["hit"], v["longest"], v["worst"])
