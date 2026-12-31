"""Causal annual OKX replay. The entry book sees decisions, never labels.

One normalized, simultaneous market panel for each hour. Every forecast,
including the right-censored cases, is retained in an indexed archive.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash, write_rows
from research_launch_panel import safe_npz
from research_launch_universe_book import FUNDS, Book
from research_launch_universe_cash import ANNUAL
from research_launch_universe_data import day, label, read_seal
from research_launch_universe_features import (
    AFTER,
    DAY,
    HOUR,
    OBSERVED,
    START,
    STOP,
    Tile,
    range_for,
    tiles,
)
from research_launch_universe_fit import (
    CALIBRATE,
    DELTA,
    OUTPUTS,
    admit,
    join,
    lesson,
    project,
)

LEDGERS = ("orders", "fills", "deals", "days")
MAIN = {
    "universe": "gate",
    "impulse": "early",
    "recent": "early",
    "response": "agreement",
    "reclaim": "reclaim",
    "strength": "persistent",
    "timeout": "time",
}


def volume(total: float):
    require(math.isfinite(total) and total >= 0, "invalid public turnover")
    # Give a generous cushion for conversion and summation at 1% participation.
    cap = 0.01 * total * (1 + 1e-8) + 10.0
    goal = FUNDS * 1.05**365
    return {
        "quote": total,
        "max_sales": cap,
        "max_final": FUNDS + cap,
        "required": goal,
        "required_fixed": FUNDS + 365 * 50,
        "excluded": bool(FUNDS + cap < goal),
        "fixed_excluded": bool(cap < 365 * 50),
        "rate_ceiling": (1 + cap / FUNDS) ** (1 / 365) - 1,
    }


def turnover(root, doc):
    rows = []
    prior = ""
    z = np.empty(0)
    for t in range(START, STOP, DAY):
        value = 0.0
        at = t
        while at < t + DAY:
            tag, j = range_for(at)
            if tag != prior:
                _, z = day(root, tag, doc["sha256"][label(tag)])
                prior = tag
            n = min(DAY - j, t + DAY - at)
            value += float(np.nansum(z[j : j + n, :, 5]))
            at += n
        rows.append({"date": stamp(t)[:10], "all_usdt": value})
    return rows, volume(math.fsum(r["all_usdt"] for r in rows))


def estimate(tile: Tile, prior):
    raw = []
    cuts = []
    for t in range(tile.start, tile.stop, HOUR):
        q, cut = tile.decision(t)
        count = min(AFTER, STOP - t)
        y = lesson(q, tile.forward(t, count))
        raw.append({**q, **y})
        cuts.append(cut)
    panel = join(raw)
    del raw
    data = {k: panel[k] for k in CALIBRATE}
    if prior is not None:
        data = join([prior, data])
    keep = int(np.searchsorted(data["tick"], tile.stop - DELTA))
    context = {k: x[keep:].copy() for k, x in data.items()}
    start = max(START, tile.start)
    off = int(np.searchsorted(panel["tick"], start))
    if start < tile.stop:
        estimates = project(data, start, tile.stop)
    else:
        estimates = {
            **{k: np.empty(0) for k in OUTPUTS},
            **{k: np.empty(0, np.int32) for k in ("history", "known", "paid")},
        }
    for key, x in estimates.items():
        vals = np.full(
            len(panel["tick"]), np.nan if key in OUTPUTS else 0, dtype=x.dtype
        )
        vals[off:] = x
        panel[key] = vals
    allowed = (
        (panel["group"] == 31) & (panel["history"] >= 24) & (panel["expected"] > 0)
    )
    times = set(panel["tick"][allowed].tolist())
    for cut in cuts:
        cut["allowed"] = int(cut["tick"] in times)
    return panel, cuts, context


def skill(z):
    running = z["tick"] >= START
    leader = running & (z["group"] == 31)
    selected = leader & (z["history"] >= 24) & (z["expected"] > 0)
    out = {}
    for k, mask in (("all", running), ("leaders", leader), ("allowed", selected)):
        known = mask & np.isfinite(z["change"])
        settled = mask & np.isfinite(z["net"])
        filled = settled & (z["fill"] == 1)
        paid = filled & np.isfinite(z["p_win"])
        movement = (
            known
            & np.isfinite(z["p_up"])
            & np.isfinite(z["low"])
            & np.isfinite(z["high"])
        )
        up = z["change"][movement] > 0
        p = z["p_up"][movement]
        wins = z["net"][paid] > 0
        w = z["p_win"][paid]
        obs = z["change"][movement]
        inside = (z["low"][movement] <= obs) & (obs <= z["high"][movement])
        out[k] = {
            "rows": int(mask.sum()),
            "known": int(known.sum()),
            "settled": int(settled.sum()),
            "filled": int(filled.sum()),
            "wins": int((z["net"][filled] > 0).sum()),
            "scored": int(paid.sum()),
            "direction": int(movement.sum()),
            "sum_p_win": float(w.sum()),
            "sum_win": int(wins.sum()),
            "sum_brier": float(((w - wins) ** 2).sum()),
            "sum_p_up": float(p.sum()),
            "sum_up": int(up.sum()),
            "sum_up_brier": float(((p - up) ** 2).sum()),
            "sum_inside80": int(inside.sum()),
        }
    return out


def aggregate(parts):
    out = {}
    for key, first in parts[0].items():
        stats = {k: sum(p[key][k] for p in parts) for k in first}
        q: dict[str, float | None] = {
            k: s for k, s in stats.items() if not k.startswith("sum_")
        }
        for k in ("p_win", "win", "brier", "p_up", "up", "up_brier", "inside80"):
            n = q["scored" if k in ("p_win", "win", "brier") else "direction"]
            q[k] = stats["sum_" + k] / n if n else None
        out[key] = q
    return out


def step(tile: Tile, z, cuts, books):
    # Restrict access to contemporaneous forecasts and the current hour of execution.
    ticks = z["tick"]
    for cut in cuts:
        t = cut["tick"]
        if t < START:
            continue
        a, b = np.searchsorted(ticks, [t, t + HOUR])
        ids = z["asset"][a:b]
        require(
            len(ids) == cut["liquid"] and np.all(np.diff(ids) > 0),
            "eligibility changed",
        )
        leader = cut["leader"]
        if leader >= 0:
            j = int(a + np.searchsorted(ids, leader))
            require(
                j < b
                and z["asset"][j] == leader
                and z["group"][j] == 31
                and bool(cut["allowed"])
                == admit(31, z["history"][j], z["expected"][j]),
                "invalid gate",
            )
        for k, book in books.items():
            i = (
                cut["btc"]
                if k == "btc"
                else (cut["placebo"] if k == "placebo" else leader)
            )
            if i < 0 or (k not in ("raw", "btc") and not cut["allowed"]):
                continue
            j = int(a + np.searchsorted(ids, i))
            require(j < b and z["asset"][j] == i, "foreign selection")
            book.request(t, int(i), float(z["price"][j]), float(z["hour"][j]))
        for offset, row in enumerate(tile.forward(t, HOUR)):
            for book in books.values():
                book.advance(t + offset, row)


def export(out: Path, study: str, pin: str, books, quality, extras):
    out.mkdir(parents=True, exist_ok=True)
    files = list(extras)
    primary = books[MAIN[study]]
    for label_name in LEDGERS:
        rows = [
            {"policy": k, **r} for k, b in books.items() for r in getattr(b, label_name)
        ]
        f = label_name + ".csv"
        write_rows(out / f, rows, None if rows else ("policy",))
        files.append(f)
    safe_npz(out / "equity.npz", **{k: np.asarray(b.curve) for k, b in books.items()})
    files.append("equity.npz")
    doc = {
        "study": study,
        "venue": "OKX spot",
        "start": FUNDS,
        "primary": MAIN[study],
        "first_tick": primary.start,
        "stop_tick": primary.stop,
        "first": stamp(primary.start),
        "stop": stamp(primary.stop),
        "previous_sha256": pin,
        "pairs": len(primary.names),
        "quality": quality,
        "accounts": {k: b.summary() for k, b in books.items()},
        "sha256": {k: file_hash(out / k) for k in sorted(files)},
    }
    _save(out / "summary.json", doc)
    return doc


def run(root: Path, pin: str, dest: Path):
    doc = read_seal(root, pin)
    names = tuple(doc["active"])
    out = _root(dest.parent, dest.name)
    require(not out.exists() or not any(out.iterdir()), "use fresh output")
    out.mkdir(exist_ok=True, parents=True)
    books = {k: Book("universe", k, names, START, STOP) for k in ANNUAL}
    prior = None
    files = []
    cuts = []
    stats = []
    positives = []
    for j, tile in enumerate(tiles(root, doc)):
        panel, clock, prior = estimate(tile, prior)
        key = f"forecasts/{j:03d}.npz"
        safe_npz(out / key, **panel)
        files.append(key)
        cuts.extend(clock)
        stats.append(skill(panel))
        step(tile, panel, clock, books)
        for pos in np.flatnonzero((panel["tick"] >= START) & (panel["group"] == 31)):
            positives.append(
                {
                    "symbol": names[panel["asset"][pos]],
                    **{k: x[pos].item() for k, x in panel.items()},
                }
            )
        print(
            j,
            stamp(tile.stop),
            len(panel["tick"]),
            len(positives),
            books["gate"].cash,
            flush=True,
        )
        del panel, tile
    require(len(cuts) == (STOP - OBSERVED) // HOUR, "missing hours")
    write_rows(out / "cuts.csv", cuts)
    write_rows(out / "leaders.csv", positives, None if positives else ("symbol",))
    values, bound = turnover(root, doc)
    write_rows(out / "turnover.csv", values)
    files += ["cuts.csv", "leaders.csv", "turnover.csv"]
    summary = aggregate(stats)
    summary["capacity"] = bound
    summary["slices"] = (STOP - START) // HOUR
    summary["max_simultaneous"] = max(c["liquid"] for c in cuts if c["tick"] >= START)
    return export(out, "universe", pin, books, summary, files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("pin")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = run(a.data, a.pin, a.output)
    for name, acc in doc["accounts"].items():
        print(
            name, acc["orders"], acc["bought"], acc["final"], acc["hit"], acc["worst"]
        )


if __name__ == "__main__":
    main()
