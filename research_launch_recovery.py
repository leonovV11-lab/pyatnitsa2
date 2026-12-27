"""V11. Reversal of idiosyncratic selling and an exit after recovering costs.

python research_launch_recovery.py prepare ROOT --first 52 --stop 100
python research_launch_recovery.py replay ROOT --first 52 --stop 100
See LAUNCH_RECOVERY_PROTOCOL.md. Research only.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from research_launch_book import Account
from research_launch_model import groups
from research_launch_panel import (
    COLUMNS,
    STEP,
    WEEK,
    load_week,
    mark_data,
    monday,
    read_npz,
    safe_npz,
    stamp,
    start,
    weekfile,
)
from research_launch_paths import EPS, REASONS, WINDOW, paths
from research_launch_rotation import Quotes
from research_launch_study import table
from research_launch_tail import DECEMBER, write
from research_launch_world import verify

SPANS = ((-29, -18), (0, 52), (52, 100), (100, 103), (103, 104))
V8 = {0: "combined_a", 52: "combined_b", 100: "extra8/result"}
CASES = ("recovery", "without_depth", "old_exit", "neither", "stress")
SOURCE = (
    "r4h",
    "residual_4h",
    "turnover_change",
    "r1h",
    "flow_change",
    "r15m",
    "flow_15m",
)
RESULT = ("entry", "exit", "in_price", "out_price", "why", "net")


def tape_choice(w):
    if -29 <= w < -18:
        return Path("prior11/study")
    if 0 <= w < 100:
        return Path("study")
    if 100 <= w < 103:
        return Path("extra8/study")
    if w == 103:
        return Path("stub10/study")
    raise ValueError("date outside recovery protocol")


def pressure(row):
    imbalance, total, count = row
    if not np.isfinite(imbalance + total + count) or not 10 <= count <= 12:
        return False
    return bool(total > 0 and 0 <= imbalance <= 1)


def setup(features, symbols, volume):
    """The input is the *entire* current liquid cross-section."""
    a = features[:, [COLUMNS.index(k) for k in SOURCE]]
    if (
        not np.isfinite(a).all()
        or not np.isfinite(volume).all()
        or symbols.shape != volume.shape
        or len(symbols) != len(a)
    ):
        raise ValueError("invalid cross-section")
    four, relative, turnover, one, delta, last, flow = a.T
    keep = (
        (four <= -0.03 + EPS)
        & (relative <= -0.025 + EPS)
        & (turnover > EPS)
        & (one >= -0.005 - EPS)
        & (one <= 0.0075 + EPS)
        & (delta > EPS)
        & (last > EPS)
        & (flow > EPS)
    )
    idx = np.flatnonzero(keep)
    return idx[np.lexsort((symbols[idx], -volume[idx], -delta[idx]))].tolist()


def baseline(root, first):
    # Read decisions, not future outcomes. Keep the original full ranking.
    if first not in V8:
        return {}
    f = pd.read_csv(
        root / V8[first] / "forecasts.csv.gz",
        usecols=lambda column: (
            column in {"time_msk", "asset", "rank", "approved", "scored"}
        ),
    )
    permitted = f[(f["approved"] == 1) & (f["scored"] == 1)]
    pairs = {
        (time, asset): int(order)
        for time, asset, order in zip(
            permitted["time_msk"], permitted["asset"], permitted["rank"], strict=True
        )
    }
    if len(pairs) != len(permitted) or any(r < 1 for r in pairs.values()):
        raise ValueError("invalid fixed list")
    return pairs


def decisions(rows, w, prior):
    from research_launch_check_recovery import decision

    n = len(rows["asset"])
    ranked = np.zeros(n, np.int32)
    fixed = np.zeros(n, np.int32)
    for part in groups(rows["tick"]):
        now = stamp(w, int(rows["tick"][part.start]))
        syms = rows["names"][rows["asset"][part]]
        volume = rows["turnover"][part]
        f = rows["features"][part]
        selected = setup(f, syms, volume)
        if selected != decision(f, tuple(syms), volume):
            raise ValueError("independent recovery ranking mismatch")
        ranked[part.start + np.asarray(selected, int)] = np.arange(1, len(selected) + 1)
        if prior:
            fixed[part] = [prior.get((now, s), 0) for s in syms]
    return ranked, fixed


class Quotes11:
    """Retrieve paths only after completing each selection."""

    def __init__(self, root, first):
        self.root = root
        self.main = Quotes(root / "raw") if first >= 0 else None
        self.extra = np.empty((0, 0, 9))
        self.mapping = {}
        self.early = {}
        if first == 100:
            from research_launch_daily import december

            if self.main is None:
                raise ValueError("missing primary inventory")
            names, self.extra = december(
                root / "extra" / "daily", self.main.archive.names
            )
            self.mapping = {s: j for j, s in enumerate(names)}
        if first == 103:
            import research_launch_daily as daily
            import research_launch_extension as ext

            names, targets, meta = ext.inventory(root)
            folder = root / "stub10" / "daily"
            pins, _ = daily._download(folder, targets, meta)
            ids, x, _ = ext.matrix(root, names, folder, targets, pins)
            self.extra = x[WEEK:]
            self.mapping = {names[k]: j for j, k in enumerate(ids)}

    def change(self, w):
        if w < 0:
            z = read_npz(self.root / "prior11" / "future" / weekfile(w))
            self.early = {
                (int(t), int(k)): x
                for t, k, x in zip(z["tick"], z["asset"], z["bars"], strict=True)
            }
            if len(self.early) != len(z["tick"]):
                raise ValueError("nonunique stored paths")

    def read(self, w, tick, key, sym):
        if w < 0:
            return self.early[(tick, key)]
        if self.main is None:
            raise ValueError("cannot cross historical periods")
        if w == 103:
            return self.extra[tick : tick + WINDOW, self.mapping[sym]]
        t = int(start(w).timestamp()) // 300 + tick
        last = t + WINDOW
        out = np.full((WINDOW, 9), np.nan)
        while t < last:
            if t >= DECEMBER:
                s = t - DECEMBER
                if sym in self.mapping:
                    out[t - last + WINDOW :] = self.extra[
                        s : s + last - t, self.mapping[sym]
                    ]
                break
            month = datetime.fromtimestamp(t * 300, UTC).strftime("%Y-%m")
            base, x = self.main.cached(sym, month)
            count = min(last - t, len(x) - (t - base))
            if count <= 0:
                raise ValueError("archive date is not aligned")
            out[t - last + WINDOW : t - last + WINDOW + count] = x[
                t - base : t - base + count
            ]
            t += count
        return out


def compute(rows, w, ranked, fixed, tape, end):
    from research_launch_check_recovery import attempt

    use = np.flatnonzero((ranked > 0) | (fixed > 0))
    ticks = rows["tick"][use]
    ok = ticks.astype(np.int64) + WINDOW + w * WEEK < end
    data = {
        k: rows[k][use] for k in ("tick", "asset", "reference", "turnover", "early")
    }
    data.update({k: rows["features"][use, COLUMNS.index(k)] for k in SOURCE})
    data.update(rank=ranked[use], fixed=fixed[use], scored=ok)
    data["names"] = rows["names"]
    data["week"] = np.asarray(w)
    tape.change(w)
    idx = use[ok]
    for k in RESULT:
        data["base_" + k] = np.where(ok, rows[k][use], 0)
    data["early"] = data["early"] & ok
    for prefix in ("", "stress_"):
        for k in RESULT:
            data[prefix + k] = np.zeros(len(use), rows[k].dtype)
    if len(idx):
        raw = np.stack(
            [
                tape.read(
                    w,
                    int(rows["tick"][i]),
                    int(rows["asset"][i]),
                    str(rows["names"][rows["asset"][i]]),
                )
                for i in idx
            ],
            axis=1,
        )
        ref = rows["reference"][idx]
        for lag, prefix in ((1, ""), (3, "stress_")):
            original = paths(raw, ref, lag=lag)
            new = paths(raw, ref, lag=lag, protect=True)
            slow = [
                attempt(raw[:, i], float(price), lag) for i, price in enumerate(ref)
            ]
            for k, value in new.items():
                atol = 1e-13 if k == "net" else 0.0
                np.testing.assert_allclose(
                    original[k], rows[prefix + k][idx], atol=atol, rtol=0.0
                )
                np.testing.assert_allclose(
                    value, [r[k] for r in slow], atol=atol, rtol=0.0
                )
                data[prefix + k][ok] = value
    return data


def prepare(root, first, stop):
    if (first, stop) not in SPANS:
        raise ValueError("wrong interval")
    fixed = baseline(root, first)
    end = stop * WEEK - (288 if first == 103 else 0)
    matched = 0
    dest = root / "recovery11" / "tape"
    tape = Quotes11(root, first)
    for w in range(first, stop):
        rows = load_week(root / tape_choice(w), w)
        candidates, old = decisions(rows, w, fixed)
        matched += int((old > 0).sum())
        data = compute(rows, w, candidates, old, tape, end)
        safe_npz(dest / weekfile(w), **data)
        print("checked", w, len(data["tick"]), flush=True)
    if len(fixed) != matched:
        raise ValueError("missing prior decision")


FIXED = ("fixed", "fixed_protect")


def usable(snapshot):
    x, y, count = snapshot
    return bool(
        np.isfinite(x + y + count) and -1 <= x <= 1 and y > 0 and 10 <= count <= 12
    )


def select(d, depth, policy):
    if policy not in (*CASES, *FIXED, "available"):
        raise ValueError("unknown mechanism")
    ranking = d["fixed"] if policy in FIXED else d["rank"]
    chosen = {}
    for part in groups(d["tick"]):
        tick = int(d["tick"][part.start])
        if tick < 0 or tick % STEP or tick // STEP >= len(depth):
            raise ValueError("mismatched depth time")
        snapshot = depth[tick // STEP]
        if policy in ("recovery", "old_exit", "stress") and not pressure(snapshot):
            continue
        if policy == "available" and not usable(snapshot):
            continue
        keep = part.start + np.flatnonzero((ranking[part] > 0) & d["scored"][part])
        priority = ranking[keep]
        if len(priority) != len(set(priority)):
            raise ValueError("duplicate choice")
        if len(keep):
            chosen[tick] = keep[np.argsort(priority)].tolist()
    return chosen


def ledger(d, policy):
    baseline_exit = policy in ("old_exit", "neither", "fixed")
    base = {k: d[k] for k in ("asset", "reference", "tick", "names", "turnover")}
    for field in RESULT:
        base[field] = d[("base_" if baseline_exit else "") + field]
        base["stress_" + field] = d["stress_" + field]
    return base


def details(w, d, depth, books):
    results = []
    states = {
        k: {
            (o["tick"], o["asset"]): o["status"]
            for o in b.orders
            if w * WEEK <= o["tick"] < (w + 1) * WEEK
        }
        for k, b in books.items()
    }
    for i, t in enumerate(d["tick"]):
        t = int(t)
        sym = str(d["names"][int(d["asset"][i])])
        key = (w * WEEK + t, sym)
        spot = depth[t // STEP]
        ok = bool(d["scored"][i])
        row = {
            "warning": stamp(w, t),
            "week": monday(w),
            "asset": sym,
            **{k: d[k][i] for k in ("rank", "fixed", "reference", "turnover", *SOURCE)},
            "intervals": spot[2],
            "depth_available": usable(spot),
            "imbalance": spot[0] if usable(spot) else "",
            "depth_usdt": spot[1] if usable(spot) else "",
            "pass_depth": pressure(spot),
            "scored": ok,
            **{k + "_status": v.get(key, "") for k, v in states.items()},
            "early": d["early"][i] if ok else "",
        }
        for prefix in ("base_", "", "stress_"):
            for name in RESULT:
                field = prefix + name
                val = d[field][i]
                row[field] = (REASONS[int(val)] if name == "why" else val) if ok else ""
        results.append(row)
    return results


def replay(root, first, stop):
    from research_launch_depth import load

    if (first, stop) not in SPANS:
        raise ValueError("unregistered interval")
    out = root / "recovery11" / ("result_" + str(first))
    out.mkdir(parents=True, exist_ok=True)
    days = 6 if first == 103 else 7
    policies = (*CASES, "available", *(FIXED if first in V8 else ()))
    books = {
        k: Account("stress" if k == "stress" else "full", first, stop, days=days)
        for k in policies
    }
    schedules: dict[str, list] = defaultdict(list)
    panel = root / tape_choice(first)
    recorded = []
    coverage = defaultdict(int)
    for w in range(first, stop):
        d = read_npz(root / "recovery11" / "tape" / weekfile(w))
        if int(d["week"]) != w:
            raise ValueError("tape date mismatch")
        depth = load(root / "depth11", w)
        if depth.shape != (days * 6, 3):
            raise ValueError("depth shape mismatch")
        marks = mark_data(panel, w)
        for k, b in books.items():
            plan = select(d, depth, k)
            entry = ledger(d, k)
            schedules[k].append((w, entry, plan))
            b.advance(w, entry, marks, plan)
        recorded.extend(details(w, d, depth, books))
        shock = (d["rank"] > 0) & d["scored"]
        coverage["ticks"] += len(depth)
        coverage["depth_ticks"] += sum(map(usable, depth))
        coverage["positive_depth_ticks"] += sum(map(pressure, depth))
        coverage["all_setups"] += int((d["rank"] > 0).sum())
        coverage["scored_setups"] += int(shock.sum())
        coverage["checked_paths"] += 2 * int(d["scored"].sum())
    for tag, field in (("depth_setups", "depth_available"), ("admitted", "pass_depth")):
        coverage[tag] = sum(
            1 for r in recorded if r["rank"] and r["scored"] and r[field]
        )
    if first in V8:
        prior = read_npz(root / V8[first] / "equity.npz")["all"]
        np.testing.assert_array_equal(books["fixed"].curve, prior)
        coverage["matched_v8_marks"] = len(prior)
    totals = {k: b.totals() for k, b in books.items()}
    checks = {}
    for k, b in books.items():
        checks[k] = verify(panel, schedules[k], b, totals[k], first, stop)
        if days == 6:
            totals[k]["return_after_first_day"] = b.curve[-1] / b.curve[288] - 1
        print("verified", first, k, checks[k], flush=True)
    report = {
        "first": first,
        "stop": stop,
        "days": days * (stop - first),
        "from_msk": monday(first),
        "until_msk": stamp(stop - 1, days * 288)[:10],
        "coverage": dict(coverage),
        "primary": "recovery",
        "accounts": totals,
        "checks": checks,
    }
    table(out / "decisions.csv", recorded)
    for field in ("orders", "trades", "weeks"):
        basename = "partial" if days == 6 and field == "weeks" else field
        table(
            out / (basename + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    write(out / "summary.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "replay"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    a = cli.parse_args()
    (prepare if a.action == "prepare" else replay)(a.root, a.first, a.stop)
