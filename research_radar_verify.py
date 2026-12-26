"""Independent check of the radar screen, paths, forecasts, and diagnostics.

One panel.load per asset. A temporary compact event stream allows the market
breadth for each minute to be completed before assigning any forecast group.
No portfolio functions, screen, simulator, or training code are imported.
"""

from __future__ import annotations

import csv
import gzip
import heapq
import json
from array import array
from collections import Counter, defaultdict
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev
from tempfile import SpooledTemporaryFile

import numpy as np

DAY = 86400
WARM = 29 * 1440
BUY = 1.0015 * 1.002
SELL = 0.9985 * 0.998
ARMS = ("prompt", "actual", "slow")
STATES = ("boundary", "inactive", "outside", "sold", "writeoff")
PRICES = {
    "no_cost": (0.0, 0.0),
    "lower_fee": (0.001, 0.0015),
    "base": (0.002, 0.0015),
    "stress": (0.003, 0.0025),
}
PATH = np.dtype([("state", "u1"), ("exit", "i4"), ("buy", "f8"), ("sell", "f8")])
EVENT = np.dtype(
    [
        ("k", "i4"),
        ("ref", "f8"),
        ("turn", "f8"),
        ("move", "f8"),
        ("fast", "?"),
        ("elevated", "?"),
        ("up", "?"),
        ("restart", "?"),
        ("paths", PATH, (3,)),
    ]
)


def _rows(p):
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames
        if not names or len(names) != len(set(names)):
            raise ValueError("invalid journal header")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("incomplete journal row")
            yield row


def _check(row, expected, context):
    if row is None:
        raise ValueError(f"missing {context}")
    for key, value in expected.items():
        if key not in row:
            raise ValueError(f"{context} missing {key}")
        actual = row[key]
        if isinstance(value, dict):
            if not isinstance(actual, dict) or set(actual) != set(value):
                raise ValueError(f"{context} inconsistent {key}")
            _check(actual, value, key)
        elif isinstance(value, (float, np.floating)):
            if (
                actual is None
                or actual == ""
                or not isclose(
                    float(actual), float(value), abs_tol=2e-13, rel_tol=1e-12
                )
            ):
                raise ValueError(f"{context} {key}: got {actual}, expected {value}")
        elif str(actual) != str(value) and not (value is None and actual == ""):
            raise ValueError(f"{context} {key}: got {actual}, expected {value}")


def _paths(events, x, valid, liquid):
    """Locate the first gap and the first tradable exit independently."""
    n = len(x)
    gaps = np.r_[np.flatnonzero(~valid), n]
    trading = np.r_[np.flatnonzero(liquid), n]
    for arm, lag in enumerate((0, 1, 3)):
        out = events["paths"][:, arm]
        start = events["k"] + 1 + lag
        ix = np.flatnonzero(start < n - 9)
        out["state"][ix] = 1
        ix = ix[liquid[start[ix]]]
        out["state"][ix] = 2
        slip = np.abs(x[start[ix], 0] / events["ref"][ix] - 1)
        ix = ix[slip <= 0.0025 + 1e-12]
        entry = start[ix]
        end = trading[np.searchsorted(trading, entry + 5)]
        gap = gaps[np.searchsorted(gaps, entry)]
        sold = end < gap
        out["state"][ix] = np.where(sold, 3, 4)
        out["exit"][ix] = np.minimum(end, gap)
        out["buy"][ix] = x[entry, 0]
        out["sell"][ix[sold]] = x[end[sold], 0]


def _seen(x, census):
    """Find the beginning of each eligible run above threshold, then apply cooldown."""
    n = len(census)
    if x.shape != (n, 6):
        raise ValueError("misaligned minute panel")
    valid = np.isfinite(x).all(axis=1) & (x[:, 3] > 0)
    liquid = valid & (x[:, 4] > 0) & (x[:, 5] > 0)
    pos = np.arange(n, dtype=np.int32)

    def streak(mask):
        return pos - np.maximum.accumulate(np.where(mask, -1, pos))

    turn = np.zeros(n)
    turn[15:] = np.convolve(np.where(valid[:-1], x[:-1, 5], 0.0), np.ones(15), "valid")
    # Resolve comparisons at rounding boundaries using just the preceding 15 bars.
    for k in np.flatnonzero(abs(turn - 20_000) < 1e-8):
        turn[k] = np.sum(x[k - 15 : k, 5])
    ready = (streak(valid) >= 16) & (streak(liquid) >= 6) & (turn >= 20_000)
    idx = np.flatnonzero(ready)
    c = x[:, 3]
    up = np.zeros(n, bool)
    up[idx] = c[idx] > c[idx - 5]
    above = np.zeros(n, bool)
    best = c[idx] / np.minimum(c[idx - 1], c[idx - 5])
    above[idx] = (SELL / BUY) * best - 1 >= 0.001
    crossed = np.diff(above.astype(np.int8), prepend=np.int8(0)) == 1
    for j, values in enumerate((valid, ready, up, above, crossed)):
        census[:, j] += values
    keep = []
    earliest = 0
    for k in np.flatnonzero(crossed[:-1]):
        if k >= earliest:
            keep.append(k)
            earliest = k + 6
    k = np.asarray(keep, dtype=np.int32)
    out = np.zeros(len(k), dtype=EVENT)
    out["k"] = k
    out["ref"] = c[k]
    out["up"] = up[k]
    out["restart"] = ~ready[k - 1]
    out["turn"] = turn[k]
    near = abs(5 * x[k, 5] - turn[k]) < 1e-8 * np.maximum(1.0, turn[k])
    for i in np.flatnonzero(near):
        out["turn"][i] = np.sum(x[k[i] - 15 : k[i], 5])
    out["elevated"] = x[k, 5] > out["turn"] / 5
    out["fast"] = SELL / BUY * (c[k] / c[k - 1]) - 1 >= 0.001
    out["move"] = SELL / BUY * (c[k] / np.minimum(c[k - 1], c[k - 5])) - 1
    _paths(out, x, valid, liquid)
    census[k, 5] += 1
    return out, int(valid[WARM - 1 : -1].sum()), int(ready[WARM - 1 : -1].sum())


def _chunks(file, start, count, symbol):
    for i in range(0, count, 128):
        file.seek(start + i * EVENT.itemsize)
        buf = file.read(min(128, count - i) * EVENT.itemsize)
        for row in np.frombuffer(buf, dtype=EVENT):
            yield int(row["k"]), symbol, row


def _collect(panel, root, scratch, record):
    names = sorted(panel.names)
    if not names or len(names) != len(set(names)):
        raise ValueError("empty or duplicated markets")
    n = WARM + (panel.end - panel.start) // 60
    census = np.zeros((n, 6), dtype=np.int32)
    assets = _rows(root / "assets.csv")
    streams = []
    present = comparable = 0
    for name in names:
        x = panel.load(name)
        if record is not None:
            record(name, x)
        events, seen, eligible = _seen(x, census)
        del x
        present += int(seen > 0)
        comparable += int(eligible > 0)
        _check(
            next(assets, None),
            {
                "asset": name,
                "available": seen,
                "comparable": eligible,
                "observations": int(np.count_nonzero(events["k"] >= WARM - 1)),
            },
            "asset counts",
        )
        streams.append(_chunks(scratch, scratch.tell(), len(events), name))
        scratch.write(events.tobytes())
    if next(assets, None) is not None:
        raise ValueError("extra market")
    observed = census[WARM - 1 : -1]
    headings = ("available", "comparable", "up", "above", "crossed", "observations")
    for j, (row, expected) in enumerate(
        zip(_rows(root / "coverage.csv.gz"), observed, strict=True)
    ):
        if int(row["stamp"]) != panel.start + j * 60 or any(
            int(row[k]) != v for k, v in zip(headings, expected, strict=True)
        ):
            raise ValueError(f"coverage mismatch at minute {j}")
    totals = observed.sum(axis=0)
    summary = {
        "markets": len(names),
        "present": present,
        "comparable": comparable,
        "minutes": len(observed),
        "bars": int(totals[0]),
        "comparable_bars": int(totals[1]),
        "median_markets": float(np.median(observed[:, 1])),
        "max_markets": int(observed[:, 1].max()),
        "above": int(totals[3]),
        "crossings": int(totals[4]),
        "observations": int(totals[5]),
        "minutes_with_ideas": int(np.count_nonzero(observed[:, 5])),
        "multi": int(np.count_nonzero(observed[:, 5] >= 2)),
        "peak": int(observed[:, 5].max()),
        "without_peers": 0,
        "accepted": 0,
    }
    return census, heapq.merge(*streams, key=lambda r: (r[0], r[1])), summary


def _model(history, day, group) -> dict:
    # The key is the Moscow day of the first instant at which an exit is known.
    # Never consume the present day's bucket, even for a late decision.
    days = [history[d, group] for d in range(day - 28, day) if (d, group) in history]
    n = len(days)
    result: dict = dict.fromkeys(
        ("p_up", "p_win", "mean", "se", "adjusted", "q10", "q50", "q90")
    )
    result.update(count=sum(len(x) for x, _ in days), days=n, accepted=False)
    if not n:
        return result
    means = [fmean(x) for x, _ in days]
    result["mean"] = fmean(means)
    result["p_up"] = fmean(up / len(x) for x, up in days)
    series = [np.frombuffer(x, dtype=np.float64) for x, _ in days]
    result["p_win"] = fmean(float(np.mean(x > 0)) for x in series)
    if n >= 2:
        se = stdev(means) / sqrt(n)
        result.update(
            se=se,
            adjusted=result["mean"] - se,
            accepted=n >= 20 and result["count"] >= 30 and result["mean"] > se,
        )
    net = np.concatenate(series)
    m = [len(x) for x in series]
    weights = np.repeat([1 / (n * c) for c in m], m)
    order = np.lexsort((weights, net))
    cum = weights[order].cumsum()
    for p in (10, 50, 90):
        result[f"q{p}"] = float(net[order[np.argmax(cum >= p / 100)]])
    return result


def _returns(path):
    if path["state"] < 3:
        return None, None
    price = float(path["buy"])
    sale = float(path["sell"])
    return sale / price - 1, sale * SELL / (price * BUY) - 1


def _outcomes(row, paths, origin, decision, counts):
    for arm, lag, p in zip(ARMS, (0, 1, 3), paths, strict=True):
        state = STATES[int(p["state"])]
        filled = int(p["state"]) >= 3
        entry = decision + lag * 60 if filled else 0
        exit_at = origin + int(p["exit"]) * 60 if filled else 0
        gross, net = _returns(p)
        _check(
            row,
            {
                arm + "_state": state,
                arm + "_entry": entry,
                arm + "_exit": exit_at,
                arm + "_buy": float(p["buy"]),
                arm + "_sell": float(p["sell"]),
                arm + "_gross": gross,
                arm + "_net": net,
            },
            arm,
        )
        counts["late_exits"] += int(state == "sold" and exit_at > entry + 300)
        counts["writeoffs"] += int(state == "writeoff")


def _distribution(prices, costs):
    # Reproduce price arithmetic at the positivity boundary. Changing the order
    # of floating point products can flip a zero result at breakeven.
    pairs = np.frombuffer(prices, dtype=np.float64).reshape(-1, 2)
    n = len(pairs)
    out = {}
    for name, (fee, impact) in costs.items():
        returns = (
            pairs[:, 1]
            * (1 - impact)
            * (1 - fee)
            / (pairs[:, 0] * (1 + impact) * (1 + fee))
            - 1
        )
        out[name] = {
            "n": n,
            "positive": int(np.count_nonzero(returns > 0)),
            "mean_pct": 100 * float(returns.mean()) if n else None,
            "median_pct": 100 * float(np.median(returns, overwrite_input=True))
            if n
            else None,
        }
    return out


class _Diagnostics:
    def __init__(self):
        self.states = {name: Counter() for name in ARMS}
        self.common = {name: array("d") for name in ARMS}
        self.filled = array("d")
        self.scores = np.zeros(7)
        self.chunk = np.zeros(7)
        self.n = 0
        self.total = 0

    def add(self, paths, f):
        self.total += 1
        for arm, p in zip(ARMS, paths, strict=True):
            self.states[arm][STATES[int(p["state"])]] += 1
        if all(p["buy"] for p in paths):
            for arm, p in zip(ARMS, paths, strict=True):
                self.common[arm].extend((p["buy"], p["sell"]))
        p = paths[1]
        if not p["buy"]:
            return
        self.filled.extend((p["buy"], p["sell"]))
        if f["p_win"] is None:
            return
        gross, net = _returns(p)
        if gross is None or net is None:
            raise ValueError("invalid scored outcome")
        win, up = float(net > 0), float(gross > 0)
        w, u = f["p_win"], f["p_up"]
        self.chunk += [
            w,
            win,
            (w - win) ** 2,
            u,
            up,
            (u - up) ** 2,
            float(f["q10"] <= net <= f["q90"]),
        ]
        self.n += 1
        if self.n % 512 == 0:
            self.scores += self.chunk
            self.chunk.fill(0.0)

    def summary(self):
        avg = (self.scores + self.chunk) / max(1, self.n)

        def quality(i):
            return (
                {
                    "n": self.n,
                    "estimated": float(avg[i]),
                    "actual": float(avg[i + 1]),
                    "brier": float(avg[i + 2]),
                }
                if self.n
                else None
            )

        return {
            "all": self.total,
            "common": len(self.common["actual"]) // 2,
            "costs": _distribution(self.common["actual"], PRICES),
            "delays": {
                a: _distribution(v, {"base": PRICES["base"]})["base"]
                for a, v in self.common.items()
            },
            "all_base_costs": _distribution(self.filled, PRICES),
            "states": {a: dict(c) for a, c in self.states.items()},
            "net": quality(0),
            "up": quality(3),
            "interval_coverage": float(avg[6]) if self.n else None,
        }


def verify(panel, root: Path, *, record=None) -> dict:
    """Validate a single venue. Optionally hand each untouched grid to the book audit."""
    if panel.venue == "binance" and (panel.start, panel.end) != (
        1732482000,
        1735506000,
    ):
        raise ValueError("expected 25 November to 30 December 2024 in Moscow")
    if panel.venue == "bybit" and (
        len(panel.names) != 16 or panel.end - panel.start != 52 * 7 * DAY
    ):
        raise ValueError("expected 16 Bybit markets over 52 weeks")
    if (
        (panel.start + 10800) % DAY
        or panel.end <= panel.start
        or (panel.end - panel.start) % DAY
    ):
        raise ValueError("expected whole Moscow days")
    with SpooledTemporaryFile(max_size=16 * 1024 * 1024) as scratch:
        census, stream, summary = _collect(panel, root, scratch, record)
        return _review(panel, root, census, stream, summary)


def _review(panel, root, census, stream, summary):
    origin = panel.start - WARM * 60
    train = _rows(root / "training.csv")
    scores = _rows(root / "forecasts.csv.gz")
    outcomes = _rows(root / "outcomes.csv.gz")
    history: dict[tuple[int, int], list] = defaultdict(lambda: [array("d"), 0])
    counts = Counter(
        {
            k: 0
            for k in (
                "warmup_observations",
                "matured_after_start",
                "restart_observations",
                "late_exits",
                "writeoffs",
                "training_groups",
                "accepted_groups",
                "known_at_midnight",
            )
        }
    )
    diag = _Diagnostics()
    current = next(stream, None)
    empty = _model({}, 0, -1)
    for day in range((panel.end - origin) // DAY):
        expected = {}
        if day >= 29:
            for group in range(8):
                f = _model(history, day, group)
                _check(
                    next(train, None),
                    {"day": origin + day * DAY, "group": group, **f},
                    "training",
                )
                expected[group] = f
                counts["training_groups"] += 1
                counts["accepted_groups"] += int(f["accepted"])
                history.pop((day - 28, group), None)
        while current is not None and current[0] + 1 < (day + 1) * 1440:
            k, symbol, e = current
            peers = int(census[k, 1]) - 1
            breadth = (int(census[k, 2]) - int(e["up"])) / peers if peers else None
            group = (
                -1
                if breadth is None
                else 4 * int(e["fast"]) + 2 * int(breadth >= 0.5) + int(e["elevated"])
            )
            main = e["paths"][1]
            if day < 29:
                counts["warmup_observations"] += 1
            else:
                t = origin + 60 * (k + 1)
                f = expected.get(group, empty)
                identity = {"stamp": t, "asset": symbol}
                _check(
                    next(scores, None),
                    {
                        **identity,
                        "reference": float(e["ref"]),
                        "turnover": float(e["turn"]),
                        "move": float(e["move"]),
                        "fast": bool(e["fast"]),
                        "elevated": bool(e["elevated"]),
                        "self_up": bool(e["up"]),
                        "breadth": breadth,
                        "group": group,
                        **f,
                    },
                    "forecast",
                )
                o = next(outcomes, None)
                _check(o, identity, "outcome")
                _outcomes(o, e["paths"], origin, t, counts)
                diag.add(e["paths"], f)
                counts["restart_observations"] += int(e["restart"])
                summary["without_peers"] += int(group == -1)
                summary["accepted"] += int(f["accepted"] and main["state"] != 0)
            if group >= 0 and main["buy"]:
                known = int(main["exit"]) + 1
                mature = known // 1440
                if mature < day:
                    raise ValueError("impossible maturity")
                counts["matured_after_start"] += int(day < 29 <= mature)
                counts["known_at_midnight"] += int(known % 1440 == 0)
                if mature >= 1:
                    block = history[mature, group]
                    gross, net = _returns(main)
                    if gross is None or net is None:
                        raise ValueError("missing outcome in training")
                    block[0].append(net)
                    block[1] += int(main["sell"] > main["buy"])
            current = next(stream, None)
    if current is not None or any(
        next(reader, None) is not None for reader in (train, scores, outcomes)
    ):
        raise ValueError("unmatched records")
    diagnostics = diag.summary()
    report = json.loads((root / "summary.json").read_bytes())
    _check(
        report,
        {
            "venue": panel.venue,
            "start": panel.start,
            "end": panel.end,
            "inputs": panel.evidence,
            "panel": summary,
            "groups": counts["training_groups"],
            "accepted_groups": counts["accepted_groups"],
            "diagnostics": diagnostics,
        },
        "summary",
    )
    return {
        "ok": True,
        "venue": panel.venue,
        **summary,
        **counts,
        "paths": 3 * diag.total,
        "paired": diagnostics["common"],
        "scored": diag.n,
        "actual_fills": len(diag.filled) // 2,
        "states": diagnostics["states"],
    }
