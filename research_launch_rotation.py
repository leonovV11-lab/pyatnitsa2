"""Separate preregistered leader experiment. No orders, no external I/O.

python research_launch_rotation.py RAW PANEL RESULTS --first 52 --stop 100
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

import research_launch_data as raw
from research_launch_book import Account
from research_launch_check_book import audit
from research_launch_panel import (
    COLUMNS,
    STEP,
    WEEK,
    Archive,
    load_week,
    mark_data,
    safe_npz,
    stamp,
    start,
)
from research_launch_paths import paths, targets
from research_launch_study import table

SIZE = 876
CASES = ("leader", "no_market", "matched", "short_exit", "stress")


def clock(prev, now, names):
    """Price on the last closed interval at t=0..41, followed by t=-36..-1."""
    out = np.full((78, names), np.nan)
    out[1:42, now["ids"]] = now["marks"][STEP - 1 : -1 : STEP]
    out[0, prev["ids"]] = prev["marks"][-1]
    out[42:, prev["ids"]] = prev["marks"][-1 - 36 * STEP : -1 : STEP]
    return out


def _rank(x):
    # Doubled midranks, with exact tie resolution. Never break a tie by the
    # arbitrary position of a name in the current listing file.
    _, inv, freq = np.unique(x, return_inverse=True, return_counts=True)
    return (2 * np.cumsum(freq) + 1 - freq)[inv]


def _others_positive(v):
    n = len(v)
    idx = v.argsort(kind="stable")
    rank = np.empty_like(idx)
    rank[idx] = np.arange(n)
    a, b = (n - 2) // 2, (n - 1) // 2
    return v[idx[a + (rank <= a).astype(int)]] + v[idx[b + (rank <= b).astype(int)]] > 0


def choose(features, eligible, asset, names, history):
    """Cross-sectional ranking, computed before reading any response."""
    empty = {"full": -1, "unfiltered": -1, "pool": []}
    vol = features[:, COLUMNS.index("vol24h")]
    live = eligible & (vol >= 0.001)
    for h in (24, 72, 144):
        live = live & np.isfinite(history[h]) & (history[h] > 0)
    loc = np.flatnonzero(live)
    if len(loc) < 20:
        return empty
    short = history[24][loc] / history[72][loc] - 1
    long = history[24][loc] / history[144][loc] - 1
    fields = [short, long, features[loc, COLUMNS.index("high_gap")], -vol[loc]]
    ranks = np.stack([_rank(v) for v in fields])
    strong = (short > 0) & (long > 0) & (ranks.min(axis=0) >= len(loc))
    order = np.lexsort((np.asarray(names)[asset[loc]], -ranks.sum(axis=0)))
    leaders = loc[order[strong[order]]]
    if not len(leaders):
        return empty
    result = {"full": -1, "unfiltered": int(leaders[0]), "pool": []}
    btc = np.flatnonzero(np.asarray(names)[asset] == "BTCUSDT")
    if len(asset) < 30 or len(btc) != 1:
        return result
    idx = int(btc[0])
    if not (
        np.isfinite(history[0][idx] + history[144][idx])
        and history[0][idx] > history[144][idx] > 0
    ):
        return result
    green = _others_positive(features[:, COLUMNS.index("r4h")]) & _others_positive(
        features[:, COLUMNS.index("r24h")]
    )
    passed = leaders[green[leaders]]
    if len(passed):
        result["full"] = int(passed[0])
        result["pool"] = loc[green[loc]].tolist()
    return result


def prior(source, w):
    obs = [item for u in range(w - 13, w - 1) for item in source[u]]
    size = len(obs)
    if size < 30:
        return {"samples": size, "p_early": None, "p_positive": None, "expected": None}
    early, net = np.array(obs).T
    return {
        "samples": size,
        "p_early": float(early.mean()),
        "p_positive": float((net > 0).mean()),
        "expected": float(net.mean()),
    }


class Quotes:
    """Load the original OHLC and activity of each selected asset, including gaps."""

    def __init__(self, root):
        self.archive = Archive(root)
        self.cached = lru_cache(maxsize=40)(self._one)

    def _one(self, symbol, m):
        first, n = raw._calendar(m)
        members, pins = self.archive._inventory(m)
        bars = np.full((n, 9), np.nan)
        if symbol in members:
            k, x = raw._decode(self.archive.root, symbol, m, pins[symbol])
            bars[k] = x
        return first // 300, bars

    def future(self, w, tick, symbol):
        offset = int(start(w).timestamp()) // 300 + int(tick)
        end = offset + SIZE
        data = np.full((SIZE, 9), np.nan)
        for m in sorted(
            {
                datetime.fromtimestamp(i * 300, UTC).strftime("%Y-%m")
                for i in (offset, end - 1)
            }
        ):
            first, bars = self.cached(symbol, m)
            a, b = max(offset, first), min(end, first + len(bars))
            data[a - offset : b - offset] = bars[a - first : b - first]
        return data


def replayable(items, names, stress):
    cols = (
        "tick",
        "asset",
        "turnover",
        "reference",
        "entry",
        "exit",
        "in_price",
        "out_price",
        "why",
    )
    values = {
        (("stress_" if stress and k in cols[4:] else "") + k): np.array(
            [r[k] for r in items]
        )
        for k in cols
    }
    return {**values, "names": names}, {r["tick"]: [j] for j, r in enumerate(items)}


def evaluate(available, roots, books, w, now, names, obs, forecasts):
    histories = {}
    for case in CASES:
        rows = available[case]
        data, choices = replayable(rows, names, case == "stress")
        books[case].advance(w, data, now, choices)
        histories[case] = (data, choices)
        signals = {
            order["tick"]: order
            for order in books[case].orders
            if order["tick"] >= w * WEEK
        }
        for row in rows:
            outcome = signals.get(w * WEEK + row["tick"])
            forecasts.append(
                {
                    "policy": case,
                    "time": stamp(w, row["tick"]),
                    "symbol": str(names[row["asset"]]),
                    "status": (outcome or {}).get("status", "not_reserved"),
                    **row,
                    **prior(obs[case], w),
                }
            )
    roots[w] = histories


def summaries(books, record, forecast, root, first, stop, out):
    # Re-read one weekly price tape at a time for all audit replays.
    accounts = {key: book.totals() for key, book in books.items()}
    checks = {}
    for key, book in books.items():

        def stream(k=key):
            for w in range(first, stop):
                data, choices = record[w][k]
                yield w, data, mark_data(root, w), choices

        other = audit(stream(), first, stop, book.name)
        np.testing.assert_allclose(other["curve"], book.curve, rtol=0.0, atol=1e-8)
        for k in ("trades", "signals", "gross", "fees", "impact", "target_weeks"):
            np.testing.assert_allclose(other[k], accounts[key][k], rtol=0, atol=1e-8)
        checks[key] = {
            "points": len(book.curve),
            "max_error": float(np.abs(other["curve"] - book.curve).max()),
        }
    table(out / "decisions.csv", forecast)
    for key in ("orders", "weeks", "trades"):
        table(
            out / (key + ".csv"),
            [
                {"policy": name, **row}
                for name, b in books.items()
                for row in getattr(b, key)
            ],
        )
    safe_npz(out / "equity.npz", **{name: b.curve for name, b in books.items()})
    return accounts, checks


def _result(x, ref, lag, short):
    from research_launch_check_rotation import attempt

    expected = attempt(x, float(ref), lag, short)
    column = x[:, None]
    base = np.array([ref])
    found = {
        **targets(column, base),
        **paths(column, base, lag=lag, long_hold=not short),
    }
    actual = {k: a[0].item() for k, a in found.items()}
    for key, v in expected.items():
        if not (np.isclose(v, actual[key], atol=1e-14, rtol=1e-14, equal_nan=True)):
            raise AssertionError((key, actual[key], v))
    return actual


def run(rawroot: Path, panel: Path, out: Path, first: int, stop: int):
    from research_launch_check_rotation import decision

    if not 0 <= first < stop <= 100:
        raise ValueError("Outside the rotation study")
    out.mkdir(exist_ok=True, parents=True)
    quotes = Quotes(rawroot)
    books = {
        key: Account("stress" if key == "stress" else "full", first, stop)
        for key in CASES
    }
    samples = {key: {} for key in CASES}
    rows_out = []
    records = {}
    counts = Counter()
    prev = mark_data(panel, first - 14)
    for w in range(first - 13, stop):
        obs = load_week(panel, w)
        now = mark_data(panel, w)
        names = tuple(obs["names"])
        tape = clock(prev, now, len(names))
        prev = now
        available = {k: [] for k in CASES}
        for tick in range(0, WEEK, STEP):
            if (stop - w) * WEEK - tick <= SIZE:
                continue
            use = np.flatnonzero(obs["tick"] == tick)
            asset = obs["asset"][use]
            history = {h: tape[tick // STEP - h // 4, asset] for h in (0, 24, 72, 144)}
            np.testing.assert_array_equal(history[0], obs["reference"][use])
            args = (obs["features"][use], obs["eligible"][use], asset, names, history)
            signals = choose(*args)
            expected = decision(*args)
            if signals != expected:
                raise AssertionError((w, tick, signals, expected))
            counts["checked_snapshots"] += 1
            if w >= first:
                counts["evaluated_snapshots"] += 1
                counts["evaluated_pairs"] += len(use)
            leader = int(signals["full"])
            matched = -1
            if leader >= 0:
                matched = int(
                    np.random.default_rng([721, w + 20, tick]).choice(signals["pool"])
                )
            ids = {
                "leader": leader,
                "no_market": int(signals["unfiltered"]),
                "short_exit": leader,
                "matched": matched,
                "stress": leader,
            }
            current = {}
            # Read the response window only after every alternative is fixed.
            for key, k in ids.items():
                if k < 0:
                    continue
                candidate = int(use[k])
                col = int(asset[k])
                if col not in current:
                    current[col] = quotes.future(w, tick, names[col])
                ref = float(obs["reference"][candidate])
                actual = _result(
                    current[col], ref, 3 if key == "stress" else 1, key == "short_exit"
                )
                counts["checked_paths"] += 1
                available[key].append(
                    {
                        "tick": tick,
                        "asset": col,
                        "reference": ref,
                        "turnover": float(obs["turnover"][candidate]),
                        **actual,
                    }
                )
        if w >= first:
            evaluate(available, records, books, w, now, names, samples, rows_out)
        for case in CASES:
            samples[case][w] = [(r["early"], r["net"]) for r in available[case]]
        print(
            stamp(w, 0),
            len(available["leader"]),
            len(available["no_market"]),
            flush=True,
        )
    accounts, checks = summaries(books, records, rows_out, panel, first, stop, out)
    warnings = {}
    for key in CASES:
        candidates = [r for r in rows_out if r["policy"] == key]
        warned = [r for r in candidates if r["status"] != "not_reserved"]
        hits = [r for r in warned if r["early"]]
        mature = [r for r in warned if r["p_early"] is not None]
        warnings[key] = {
            "candidates": len(candidates),
            "warnings": len(warned),
            "hits": len(hits),
            "lead_minutes": float(np.median([r["lead"] for r in hits]))
            if hits
            else None,
            "with_prior": len(mature),
            "predicted_success": float(np.mean([r["p_positive"] for r in mature]))
            if mature
            else None,
            "actual_success": float(np.mean([r["net"] > 0 for r in mature]))
            if mature
            else None,
        }
    result = {
        "first": first,
        "stop": stop,
        "accounts": accounts,
        "checks": checks,
        "counts": dict(counts),
        "warnings": warnings,
    }
    (out / "summary.json").write_text(
        json.dumps(
            result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf8",
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "panel", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    args = cli.parse_args()
    run(args.raw, args.panel, args.out, args.first, args.stop)
