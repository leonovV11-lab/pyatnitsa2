"""Frozen forward OKX study. Train-input fingerprints are verified before evaluation.

Weekly scoring sees features only. A post-decision pass records the isolated
outcomes and their calibration separately from the shared portfolio.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root
from research_launch_day_study import write_rows
from research_launch_panel import safe_npz
from research_launch_response_fit import SELECTIONS, choose, restore, score
from research_launch_response_panel import TEST_STOP, holdout, panels
from research_launch_universe_book import Book
from research_launch_universe_cash import RESPONSE
from research_launch_universe_data import read_json, read_seal
from research_launch_universe_features import HOUR, LOOKBACK, STOP
from research_launch_universe_study import export


def books_for(names, start, stop, exact):
    return {
        k: Book("response", k, names, start, stop, decimal_thresholds=exact)
        for k in RESPONSE
    }


def advance(books, state, tile, z, pred):
    tick = z["tick"]
    names = tile.names
    require(pred.shape == (len(tick), 3), "prediction length")
    chosen = {k: np.zeros(len(tick), np.int8) for k in SELECTIONS}
    clocks = []
    left = 0
    for t in range(tile.start, tile.stop, HOUR):
        right = int(np.searchsorted(tick, t, side="right"))
        require(np.all(tick[left:right] == t), "mixed time slices")
        sl = slice(left, right)
        ids = z["asset"][sl]
        pos = t - tile.start + LOOKBACK
        require(
            np.array_equal(z["price"][sl], tile.raw[pos - 1, ids, 3]),
            "decision price mismatch",
        )
        row = choose(t, names, ids, pred[sl], state)
        for k, picks in row.items():
            for rank, j in enumerate(picks, 1):
                chosen[k][left + j] = rank
        for policy, b in books.items():
            for j in row.get(policy, row["agreement"]):
                i = left + j
                b.request(
                    t, int(z["asset"][i]), float(z["price"][i]), float(z["hour"][i])
                )
        for offset in range(HOUR):
            for b in books.values():
                b.advance(t + offset, tile.raw[pos + offset])
        clocks.append(
            {
                "tick": t,
                "eligible": right - left,
                "positive": int((pred[sl] > 0).all(axis=1).sum()),
                **{k: len(q) for k, q in row.items()},
            }
        )
        left = right
    require(left == len(tick), "leftover candidates")
    return {"tick": tick, "asset": z["asset"], "pred": pred, **chosen}, clocks


def scorecard(z, w):
    estimates = np.median(w["pred"], axis=1)
    consensus = (w["pred"] > 0).all(axis=1)
    masks = {
        "all": np.ones(len(estimates), bool),
        "positive": consensus,
        **{k: w[k] > 0 for k in SELECTIONS},
    }
    stats = {}
    for key, mask in masks.items():
        settled = mask & (z["fill"] >= 0)
        filled = settled & (z["fill"] == 1)
        net = z["net"][settled]
        forecast = estimates[settled]
        stats[key] = {
            "count": int(mask.sum()),
            "settled": int(settled.sum()),
            "filled": int(filled.sum()),
            "won": int(np.sum(z["net"][filled] > 0)),
            "sum_prediction": float(np.sum(forecast)),
            "sum_result": float(net.sum()),
            "sum_square": float(np.sum((forecast - net) ** 2)),
            "sum_null": float(np.sum(net**2)),
        }
    return stats


def rollup(parts):
    summary = {}
    for key, record in parts[0].items():
        row = {k: sum(p[key][k] for p in parts) for k in record}
        n = row["settled"]
        q: dict[str, float | None] = {
            k: v for k, v in row.items() if not k.startswith("sum_")
        }
        q.update(
            predicted=row["sum_prediction"] / n if n else None,
            actual=row["sum_result"] / n if n else None,
            mse=row["sum_square"] / n if n else None,
            mse_zero=row["sum_null"] / n if n else None,
        )
        summary[key] = q
    return summary


def run(
    root: Path,
    year: Path,
    additional: Path,
    model_pin: str,
    panel_pin: str,
    destination: Path,
):
    out = _root(destination.parent, destination.name)
    require(not out.exists() or not any(out.iterdir()), "use a fresh destination")
    models, fit = restore(_root(root, "panels/train"), _root(root, "models"), model_pin)
    train = read_json(_root(root, "panels/train/manifest.json"), fit["previous_sha256"])
    test = _root(root, "panels/test")
    doc = read_json(_root(test, "manifest.json"), panel_pin)
    exact = bool(doc.get("decimal_thresholds", False))
    pins = doc["previous_sha256"]
    require(
        fit["data_sha256"] == pins["year"]
        and bool(train.get("decimal_thresholds", False)) == exact,
        "unmatched estimators",
    )
    previous = read_seal(year, pins["year"])
    latest = read_seal(additional, pins["next"], "next")
    names = tuple(sorted(set(previous["active"]).union(latest["active"])))
    require(tuple(doc["names"]) == names, "wrong test universe")
    out.mkdir(exist_ok=True, parents=True)
    state = {k: {} for k in SELECTIONS}
    books = books_for(names, STOP, TEST_STOP, exact)
    stats = []
    clock = []
    files = []
    raw = holdout((year, previous), (additional, latest), names)
    for tile, (key, z) in zip(raw, panels("test", test, panel_pin), strict=True):
        predictions = score(models, z["X"])
        selected, cuts = advance(books, state, tile, z, predictions)
        clock.extend(cuts)
        name = "forecasts/" + key
        safe_npz(out / name, **selected)
        files.append(name)
        stats.append(scorecard(z, selected))
        print(
            key,
            stamp(tile.stop),
            len(z["tick"]),
            len(books["agreement"].orders),
            flush=True,
        )
        del tile, z, predictions, selected
    require(len(clock) == (TEST_STOP - STOP) // HOUR, "missing hour")
    write_rows(out / "cuts.csv", clock)
    files.append("cuts.csv")
    quality = {
        **rollup(stats),
        "models_sha256": model_pin,
        "decimal_thresholds": exact,
        "slices": len(clock),
        "max_simultaneous": max(r["eligible"] for r in clock),
    }
    require(
        quality["all"]["count"] == doc["rows"]
        and quality["all"]["settled"] == doc["settled"],
        "incomplete forecast set",
    )
    return export(out, "response", panel_pin, books, quality, files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "year", "additional"):
        p.add_argument(k, type=Path)
    p.add_argument("model_pin")
    p.add_argument("panel_pin")
    p.add_argument("destination", type=Path)
    doc = run(**vars(p.parse_args()))
    for k, q in doc["accounts"].items():
        print(k, q["bought"], q["won"], q["final"], q["hit"], q["longest"], q["worst"])


if __name__ == "__main__":
    main()
