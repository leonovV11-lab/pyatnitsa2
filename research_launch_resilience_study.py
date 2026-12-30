"""Historical OKX recovery calibration and the five portfolio comparisons.

All future measurements are separated from the allowlisted inputs for
prediction and accounting. Unmeasurable events remain unknown in the report.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_features import FACTORS, LIFE, STEP
from research_launch_adaptive_fit import TRAIN
from research_launch_adaptive_study import mean
from research_launch_adaptive_verify import require
from research_launch_barrier_event import LABELS
from research_launch_barrier_study import LEDGERS
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_okx_book import AMOUNT
from research_launch_okx_source import active, sha
from research_launch_panel import safe_npz
from research_launch_resilience_book import replay
from research_launch_resilience_fit import rolling
from research_launch_resilience_history import SERIES, calendar, panels
from research_launch_resilience_observed import FILES

TABLES = {k + ".csv" for k in (*LEDGERS, "cuts")} | {
    "forecasts.npz",
    "sources.json",
    "models.npz",
    "equity.npz",
}


def read(previous: Path, series: str, pin: str):
    _, start, stop = calendar(series)
    raw = _read(_file(_root(previous, "manifest.json")), 10000)
    require(sha(raw) == pin, "wrong observation pin")
    info = json.loads(raw, object_pairs_hook=_object)
    require(
        (info["venue"], info["series"], info["first"], info["stop"], info["warm"])
        == ("OKX spot", series, stamp(start), stamp(stop), stamp(start - TRAIN))
        and set(info["sha256"]) == set(FILES),
        "different market dates",
    )
    for k in FILES:
        require(
            file_hash(_file(_root(previous, k))) == info["sha256"][k],
            "changed observation " + k,
        )
    source = json.loads(
        _read(previous / "sources.json", 300000), object_pairs_hook=_object
    )
    require(source["series"] == series, "source mismatch")
    z = unpack(previous / "market.npz")
    y = unpack(previous / "outcomes.npz")
    names = tuple(active())
    require(
        tuple(z.pop("names")) == names and tuple(z.pop("factors")) == FACTORS,
        "changed inventory",
    )
    require(
        set(y) == {"tick", "asset", *LABELS} and not set(LABELS).intersection(z),
        "outcome input columns",
    )
    for k in ("tick", "asset"):
        require(np.array_equal(z[k], y.pop(k)), "shifted outcome key")
    t = z["tick"]
    edge = t + LIFE > stop
    require(
        info["rows"] == len(t)
        and info["known"] == np.isfinite(y["net"]).sum()
        and info["eligible"] == (t >= start).sum()
        and all(len(v) == len(t) for v in (*y.values(), *z.values())),
        "wrong coverage",
    )
    require(
        np.isnan(y["net"][edge]).all()
        and np.array_equal(np.isfinite(y["net"]), np.isfinite(y["change"])),
        "unknown outcomes",
    )
    body = _read(previous / "cuts.csv", 4000000)
    dates = list(csv.DictReader(io.StringIO(body.decode("utf-8"))))
    require(
        len(dates) == info["slices"] and len(dates) * STEP == stop - start + TRAIN,
        "wrong cut count",
    )
    for row, tick in zip(dates, range(start - TRAIN, stop, STEP), strict=True):
        require(
            int(row["tick"]) == tick and row["msk"] == stamp(tick), "misaligned date"
        )
    return {**z, **y}, dates[TRAIN // STEP :], source


def cuts(observed, s, models, start, stop):
    result = []
    if len(observed) * STEP != stop - start:
        raise ValueError("missing study cut")
    for t, o in zip(range(start, stop, STEP), observed, strict=True):
        day = (t - start) // DAY
        a, b = np.searchsorted(s["tick"], [t, t + STEP])
        require(
            int(o["tick"]) == t
            and b - a == int(o["eligible"])
            and int(o["edge"]) == int(t + LIFE > stop),
            "changed eligibility",
        )
        require(
            np.all(s["regime"][a:b] == int(o["regime"]))
            and np.count_nonzero(s["local_rank"][a:b]) == int(o["local_ranked"]),
            "changed signal",
        )
        result.append(
            {
                **o,
                "refit": int(models["tick"][day]),
                "allowed": int(models["allowed"][day]),
                "ranked": int(np.count_nonzero(s["rank"][a:b])),
                "raw_ranked": int(np.count_nonzero(s["raw_rank"][a:b])),
            }
        )
    return result


def samples(s, mask):
    known = mask & np.isfinite(s["net"])
    valid = known & np.isfinite(s["expected"])
    paid = valid & (s["fill"] == 1)
    move = s["change"]
    result = {
        "rows": int(mask.sum()),
        "known": int(known.sum()),
        "scored": int(valid.sum()),
        "filled": int(paid.sum()),
        "wins": int((s["net"][paid] > 0).sum()),
        "expected": mean(s["expected"][valid]),
        "actual": mean(s["net"][valid]),
        "conditional": mean(s["conditional"][paid & np.isfinite(s["conditional"])]),
        "actual_conditional": mean(s["net"][paid]),
        "inside_80": mean(
            (move[valid] >= s["low"][valid]) & (move[valid] <= s["high"][valid])
        ),
        "median_error": mean(abs(move[valid] - s["median"][valid])),
    }
    for name, selected, actual in (
        ("up", valid, move > 0),
        ("win", paid, s["net"] > 0),
        ("hit", paid, s["event"] == 1),
        ("fill", valid, s["fill"] == 1),
    ):
        key = "p_" + name
        use = selected & np.isfinite(s[key])
        p = s[key][use]
        y = actual[use]
        result[key] = mean(p)
        result[name] = mean(y)
        result[name + "_brier"] = mean((p - y) ** 2)
        result[name + "_rows"] = len(p)
    return result


def actuals(b):
    orders = {r["order"]: r for r in b.orders}
    trial = [
        (q["pnl"] > 0, orders[q["order"]]["p_win"])
        for q in b.deals
        if np.isfinite(orders[q["order"]]["p_win"])
    ]
    return {
        "predicted_deals": len(trial),
        "estimated_win": mean([p for _, p in trial]),
        "actual_win": mean([a for a, _ in trial]),
        "win_brier": mean([(p - a) ** 2 for a, p in trial]),
        "days_up_50": sum(int(x["end"] - x["start"] >= 50.0) for x in b.days),
        "last_incomplete_orders": sum(int(r["tick"] + LIFE > b.stop) for r in b.orders),
    }


def quality(data, models, clock, books):
    out = {
        "slices": len(clock),
        "assets": len(np.unique(data["asset"])),
        "restorations": sum(int(r["regime"]) for r in clock),
        "allowed_days": int(models["allowed"].sum()),
        "accounts": {k: actuals(b) for k, b in books.items()},
    }
    for group, mask in (
        ("all", data["group"] >= 0),
        ("local", data["local_rank"] > 0),
        ("raw", data["raw_rank"] > 0),
        ("selected", data["rank"] > 0),
        ("declined", (data["raw_rank"] > 0) & (data["rank"] == 0)),
    ):
        out[group] = samples(data, mask)
    return out


def export(out, series, pin, books, s, clock, source, models):
    _, start, stop = calendar(series)
    out.mkdir(exist_ok=True, parents=True)
    names = tuple(active())
    accounts = {n: b.summary() for n, b in books.items()}
    for label in LEDGERS:
        rows = []
        for name, b in books.items():
            seq = b.inventory() if label == "inventory" else getattr(b, label)
            rows.extend({"policy": name, **r} for r in seq)
        write_rows(out / (label + ".csv"), rows, None if rows else ("policy",))
    write_rows(out / "cuts.csv", clock)
    safe_npz(
        out / "forecasts.npz",
        **s,
        names=np.asarray(names, dtype=str),
        factors=np.asarray(FACTORS, dtype=str),
    )
    safe_npz(out / "models.npz", **models)
    safe_npz(out / "equity.npz", **{k: np.asarray(b.curve) for k, b in books.items()})
    _save(out / "sources.json", source)
    doc = {
        "venue": "OKX spot",
        "series": series,
        "primary": "stable",
        "pairs": len(names),
        "first": stamp(start),
        "stop": stamp(stop),
        "start": AMOUNT,
        "observation_sha256": pin,
        "quality": quality(s, models, clock, books),
        "accounts": accounts,
        "sha256": {k: file_hash(out / k) for k in sorted(TABLES)},
    }
    _save(out / "summary.json", doc)
    return doc


def run(series: str, history: Path, previous: Path, pin: str, destination: Path):
    _, start, stop = calendar(series)
    out = _root(destination.parent, destination.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use fresh study folder")
    z, observed, source = read(previous, series, pin)
    preds, models = rolling(z, start, stop)
    n = int(np.searchsorted(z["tick"], start))
    s = {**{k: v[n:].copy() for k, v in z.items()}, **preds}
    del z, preds
    clock = cuts(observed, s, models, start, stop)

    def checked():
        for p, segment in zip(panels(history, series), source["segments"], strict=True):
            require(
                segment
                == {
                    "start": stamp(p.start),
                    "stop": stamp(p.stop),
                    "packets": p.packets,
                },
                "new prices in portfolio",
            )
            yield p
            del p

    books = replay(start, stop, checked(), s, tuple(active()))
    return export(out, series, pin, books, s, clock, source, models)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=SERIES)
    p.add_argument("history", type=Path)
    p.add_argument("observations", type=Path)
    p.add_argument("manifest")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = run(a.series, a.history, a.observations, a.manifest, a.output)
    print(doc["quality"]["selected"])
    for k, v in doc["accounts"].items():
        print(k, v["orders"], v["bought"], v["final"], v["hit"], v["best"])


if __name__ == "__main__":
    main()
