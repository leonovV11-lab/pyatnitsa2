"""Separate diagnostics that cannot alter a historical run or send orders.

Hindsight deliberately looks at a completed outcome. It is not a forecast,
a proof of an upper bound or a selectable policy of any main account.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_book import Book
from research_launch_adaptive_data import calendar as old_calendar
from research_launch_adaptive_data import history
from research_launch_adaptive_features import LIFE, STEP, View
from research_launch_adaptive_fit import (
    PROJECTIONS,
    REFIT,
    TRAIN,
    fit,
    forecast,
    ranked,
)
from research_launch_adaptive_label import Observation
from research_launch_adaptive_study import LABELS, pack
from research_launch_adaptive_verify import TABLES, close, require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash, write_rows
from research_launch_flow_history import Panel, calendar, panels
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_okx_fills import Grid
from research_launch_okx_source import sha
from research_launch_panel import safe_npz


def change_step(grids: tuple[Grid, ...], power: int):
    if power not in (-1, 1):
        raise ValueError("unregistered price grid")
    return tuple(replace(g, tick=g.tick * Decimal(10) ** power) for g in grids)


def bookset(
    series: str, names: tuple[str, ...], grids: tuple[Grid, ...], start: int, stop: int
):
    def new(grid):
        return Book("adaptive", names, grid, start, stop)

    out = {"reference": new(grids)}
    if series == "Q":
        out["coarse"] = new(change_step(grids, 1))
        out["fine"] = new(change_step(grids, -1))
    elif series in ("D", "T"):
        out.update({k: new(grids) for k in ("no_cost", "legacy", "hindsight")})
        out["no_cost"].costs = replace(out["no_cost"].costs, fee=0.0, impact=0.0)
    else:
        raise ValueError("unknown calendar")
    return out


def hindsight(net: np.ndarray, limits: np.ndarray):
    money = net * np.minimum(100.0, limits)
    use = np.isfinite(money) & (money > 0)
    return {
        "rank": ranked(money, use),
        "expected": np.full(len(money), np.nan),
        "p_win": np.full(len(money), np.nan),
        "p_fill": np.full(len(money), np.nan),
    }


def at(z: dict, t: int, names: tuple[str, ...]):
    a, b = np.searchsorted(z["tick"], [t, t + STEP])
    sl = slice(a, b)
    if not np.all(z["tick"][sl] == t):
        raise ValueError("unaligned stored view")
    # seen and breadth are only decorative in the execution replay. The
    # training regressors consume the original stored feature matrix.
    v = View(
        t,
        names,
        len(names),
        z["asset"][sl],
        z["price"][sl],
        z["hour"][sl],
        z["limit"][sl],
        z["trail"][sl],
        z["beta"][sl],
        0.0,
        z["x"][sl],
    )
    return v, sl


def reference(path: Path):
    src = _file(_root(path, "summary.json"))
    doc = json.loads(_read(src, 300000), object_pairs_hook=_object)
    file = _file(_root(path, "forecasts.npz"))
    if file_hash(file) != doc["sha256"]["forecasts.npz"]:
        raise ValueError("unexpected V21 forecasts")
    with np.load(file, allow_pickle=False) as z:
        return {k: z[k] for k in ("tick", "asset", "rank", "all_rank", *PROJECTIONS)}


def compare(ref: dict, t: int, v: View, p: dict):
    i, j = np.searchsorted(ref["tick"], [t, t + STEP])
    sl = slice(i, j)
    require(
        np.all(ref["tick"][sl] == t) and np.array_equal(ref["asset"][sl], v.ids),
        "different V21 set",
    )
    for k in (*PROJECTIONS, "rank", "all_rank"):
        close(ref[k][sl], p[k], k)
    return j - i


def iterate(
    series: str,
    start: int,
    stop: int,
    segments: Iterable[Panel],
    train: dict,
    z: dict,
    prior: Path | None = None,
):
    books = {}
    old_rows = []
    learned: dict[int, Observation] = {}
    next_tick = start
    cursor = start - TRAIN
    matched = 0
    model = None
    for j, panel in enumerate(segments):
        require(
            panel.start == next_tick and panel.stop <= stop, "incorrect panel order"
        )
        names = panel.names
        if "names" in z:
            require(tuple(z["names"]) == names, "changed asset list")
        if not books:
            books = bookset(series, names, panel.grids, start, stop)
        prev = (
            reference(_root(prior, "ABO"[j]))
            if prior is not None and series == "D"
            else None
        )
        for t in range(panel.start, panel.stop, STEP):
            q, sl = at(z, t, names)
            main = {k: z[k][sl] for k in ("rank", "p_win", "expected", "p_fill")}
            actions = {name: main for name in books}
            if series != "Q":
                if (t - start) % REFIT == 0:
                    for k in list(learned):
                        if k < t - TRAIN:
                            del learned[k]
                    while cursor < t - LIFE:
                        src = train if cursor < start else z
                        v, batch = at(src, cursor, names)
                        learned[cursor] = Observation(
                            q=v, **{k: src[k][batch] for k in LABELS}
                        )
                        cursor += STEP
                    model = fit(t, learned)
                actions["legacy"] = forecast(q, model)
                if prev is not None:
                    matched += compare(prev, t, q, actions["legacy"])
                old_rows.append(
                    {"tick": z["tick"][sl], "asset": q.ids, **actions["legacy"]}
                )
                actions["hindsight"] = hindsight(z["net"][sl], q.limit)
            ix = t - panel.stop + len(panel.raw)
            for name, b in books.items():
                b.step(q, actions[name], panel.raw[ix : ix + STEP])
        next_tick = panel.stop
        del panel
    require(next_tick == stop, "unfinished controls")
    return books, pack(old_rows) if old_rows else {}, int(matched)


def quarter(primary: Path, prior: Path):
    names, grids, raw, pins = history("Q", primary, _root(prior, "extra"))
    _, s, e = old_calendar("Q")
    yield Panel(s, e, names, grids, raw, pins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=["Q", "D", "T"])
    p.add_argument("primary", type=Path)
    p.add_argument("prior", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    a = p.parse_args()
    v21 = a.series == "Q"
    parent = _root(a.prior if v21 else a.root, "results")
    folder = _root(parent, a.series)
    control = _root(_root(a.root, "controls"), a.series)
    if control.exists() and any(control.iterdir()):
        raise ValueError("existing diagnostic")
    body = _read(_file(_root(folder, "summary.json")), 300000)
    require(sha(body) == a.digest, "different source run")
    s = json.loads(body, object_pairs_hook=_object)
    require(s["series"] == a.series and set(s["sha256"]) == TABLES, "wrong profile")
    for k in TABLES:
        require(file_hash(_file(_root(folder, k))) == s["sha256"][k], "modified file")
    _, start, stop = (old_calendar if v21 else calendar)(a.series)
    require(s["first"] == stamp(start) and s["stop"] == stamp(stop), "wrong dates")
    z = unpack(folder / "forecasts.npz")
    tr = unpack(folder / "training.npz") if not v21 else {}
    data = (
        quarter(a.primary, a.prior)
        if v21
        else panels(a.primary if a.series == "D" else _root(a.root, "extra"), a.series)
    )
    books, legacy, count = iterate(
        a.series, start, stop, data, tr, z, _root(a.prior, "results")
    )
    if a.series == "D":
        require(count == len(z["tick"]), "incomplete legacy verification")
    doc = {name: b.summary() for name, b in books.items()}
    require(s["accounts"][s["primary"]] == doc["reference"], "reference changed")
    with np.load(folder / "equity.npz", allow_pickle=False) as u:
        close(books["reference"].curve, u[s["primary"]], "reference NAV")
    control.mkdir(parents=True, exist_ok=True)
    for label in ("orders", "deals", "fills", "days", "exits", "inventory"):
        rows = []
        for name, b in books.items():
            items = b.inventory() if label == "inventory" else getattr(b, label)
            rows.extend({"policy": name, **r} for r in items)
        write_rows(control / (label + ".csv"), rows, None if rows else ("policy",))
    safe_npz(
        control / "equity.npz",
        **{name: np.asarray(b.curve) for name, b in books.items()},
    )
    if legacy:
        safe_npz(control / "legacy.npz", names=z["names"], **legacy)
    result = {
        "series": a.series,
        "accounts": doc,
        "first": stamp(start),
        "stop": stamp(stop),
        "legacy_compared": count,
        "source": a.digest,
        "sha256": {f.name: file_hash(f) for f in sorted(control.iterdir())},
        "diagnostic_only": True,
        "hindsight_uses_future": not v21,
    }
    _save(control / "summary.json", result)
    for k, v in doc.items():
        print(k, v["bought"], v["final"], v["hit"], v["best"])


if __name__ == "__main__":
    main()
