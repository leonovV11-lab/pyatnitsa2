"""V9. Frozen V8 warnings, 30-minute confirmation, and a common cash ledger.

python research_launch_confirm.py prepare ROOT --first -5 --stop 103
python research_launch_confirm.py replay ROOT --first 0 --stop 52
See LAUNCH_CONFIRM_PROTOCOL.md for the precise, predeclared comparison.
"""

from __future__ import annotations

import argparse
from math import fsum
from pathlib import Path

import numpy as np

from research_launch_book import Account
from research_launch_check_confirm import choose, reference
from research_launch_check_paths import reference as scalar
from research_launch_daily import december
from research_launch_learn import context_hash, get_raw, materialize
from research_launch_model import groups, inputs, validation
from research_launch_panel import (
    LENGTH,
    STEP,
    WEEK,
    Archive,
    load_week,
    mark_data,
    monday,
    read_npz,
    safe_npz,
    stamp,
    start,
    weekfile,
)
from research_launch_paths import EPS, WINDOW, paths
from research_launch_study import compressed, table
from research_launch_tail import DECEMBER, FIRST, STOP, november, window, write
from research_launch_world import verify

ARMS = ("all", "tape")
PHASE = 6
POLICIES = (
    "gated",
    "immediate",
    "delay",
    "confirmed",
    "tape_gated",
    "tape_confirmed",
    "stress",
)
RANGES = ((0, 52), (52, FIRST), (FIRST, STOP))


def assess(closed: np.ndarray, ref: np.ndarray):
    """Use all liquid pairs at the warning, including those outside the watch."""
    if (
        ref.ndim != 1
        or closed.shape != (12, ref.size, 9)
        or not (np.isfinite(ref) & (ref > 0)).all()
    ):
        raise ValueError("need exactly 12 completed bars and positive reference prices")
    close, volume, bought = (closed[:, :, i] for i in (3, 5, 8))
    good = (
        np.isfinite(close)
        & (close > 0)
        & np.isfinite(volume)
        & (bought >= 0)
        & (bought <= volume)
    )
    amounts = volume.reshape(2, 6, -1).sum(1)
    active = bought.reshape(2, 6, -1).sum(1)
    useful = good.reshape(2, 6, -1).all(1) & (amounts > 0)
    earlier, current = np.divide(
        active, amounts, out=np.full_like(amounts, np.nan, dtype=float), where=useful
    )
    valid = useful[1]
    changes = close[6:] / ref - 1
    move = changes[-1]
    center = float(np.median(move[valid])) if valid.sum() >= 30 else float("nan")
    confirmed = (
        valid
        & (move > EPS)
        & (move > center + EPS)
        & (current > 0.5 + EPS)
        & (current > earlier + EPS)
        & (changes > -0.025 + EPS).all(0)
        & (changes < 0.01 - EPS).all(0)
    )
    return {
        "valid": valid,
        "confirmed": confirmed,
        "center": center,
        "previous": earlier,
        "current": current,
        "move": move,
        "low": np.min(changes, 0),
        "high": np.max(changes, 0),
        "reference": close[-1],
        "turnover": volume.sum(0),
    }


def rank(names, eligible, p):
    """There is deliberately no post-warning input to the ranking."""
    if (
        not (names.shape == eligible.shape == p.shape)
        or p.ndim != 1
        or eligible.dtype != bool
    ):
        raise ValueError("misaligned predictions")
    which = np.flatnonzero(eligible)
    score = p[which]
    if not (np.isfinite(score) & (score >= 0) & (score <= 1)).all():
        raise ValueError("invalid probability")
    order = np.lexsort((names[which], -score))
    return which[order[: (len(which) + 9) // 10]]


def selected(order, valid, confirmed):
    early = order[:2]
    return {
        "watch": order.tolist(),
        "immediate": early.tolist(),
        "delay": early[valid[early]].tolist(),
        "confirm": order[confirmed[order]][:2].tolist(),
    }


def per_tick(d, arm):
    use = d["chosen_" + arm]
    net = d["net"][use]
    return [float(net[t].mean()) for t in groups(d["tick"][use])]


def gate(w, previous):
    """Equal weight per nonempty instant before allocation. Misses have zero net."""
    if set(previous) != set(validation(w)):
        raise ValueError("need only the four mature weeks before the embargo")
    results = [v for k in validation(w) for v in previous[k]]
    if not np.isfinite(results).all():
        raise ValueError("non-finite result")
    n = len(results)
    mean = fsum(results) / n if n else None
    return {
        "instants": n,
        "mean": mean,
        "enabled": n >= 30 and mean is not None and mean > 0.0,
    }


def evaluate(paths_in, ref):
    """Only after decisions have been frozen. Cross-check every delayed path."""
    out = {}
    for lag, prefix in ((1, ""), (3, "stress_")):
        replay = paths(paths_in, ref, lag=lag)
        expected = [scalar(paths_in[:, j], ref[j], lag) for j in range(len(ref))]
        for k, actual in replay.items():
            np.testing.assert_allclose(
                actual,
                [d[k] for d in expected],
                atol=1e-14 if k == "net" else 0.0,
                rtol=0.0,
            )
            out[prefix + k] = actual
    return out


def warnings(rows, prob, ids, x):
    """Rows are the union of two fixed watchlists, with independent ranks."""
    records = []
    audited = 0
    if x.shape != (LENGTH + PHASE, len(ids), 9) or np.any(np.diff(ids) <= 0):
        raise ValueError("missing 30-minute tail or unsorted assets")
    for section in groups(rows["tick"]):
        t = int(rows["tick"][section.start])
        cut = WEEK + t
        asset = rows["asset"][section]
        syms = rows["names"][asset]
        cols = np.searchsorted(ids, asset)
        if (
            t % STEP
            or not 0 <= t < WEEK
            or np.any(np.diff(asset) <= 0)
            or not np.array_equal(ids[cols], asset)
        ):
            raise ValueError("unexpected market cross-section")
        eligible = rows["eligible"][section]
        initial = rows["reference"][section]
        scores = {arm: prob[arm][section] for arm in ARMS}
        order = {arm: rank(syms, eligible, scores[arm]) for arm in ARMS}
        watch = np.union1d(*order.values()).astype(int)
        # No price later than t+30 min is passed into the selection.
        closed = x[cut - 6 : cut + PHASE, cols]
        np.testing.assert_array_equal(closed[5, :, 3], initial)
        v = assess(closed, initial)
        valid, confirmed, center = reference(closed, initial)
        np.testing.assert_array_equal(valid, v["valid"])
        np.testing.assert_array_equal(confirmed, v["confirmed"])
        np.testing.assert_allclose(
            center, v["center"], atol=1e-14, rtol=0.0, equal_nan=True
        )
        d = {k: a[watch] for k, a in v.items() if k != "center"}
        d["center"] = np.full(len(watch), center)
        d["breadth"] = np.full(len(watch), valid.sum(), np.int32)
        for arm in ARMS:
            decision = selected(order[arm], v["valid"], v["confirmed"])
            other = choose(tuple(syms), eligible, scores[arm], valid, confirmed)
            if decision != other:
                raise AssertionError("independent decision mismatch")
            which = np.zeros(len(asset), np.int32)
            which[order[arm]] = np.arange(len(order[arm])) + 1
            d["rank_" + arm] = which[watch]
            d["p_" + arm] = scores[arm][watch]
            d["chosen_" + arm] = np.isin(watch, decision["confirm"])
        audited += 1
        if not len(watch):
            continue
        # Outcomes for both controls are computed only for this frozen union.
        index = section.start + watch
        for k in ("asset", "tick", "early", "lead", "hit"):
            d[k] = rows[k][index]
        for k in (
            "reference",
            "turnover",
            "entry",
            "exit",
            "in_price",
            "out_price",
            "why",
            "net",
        ):
            d["initial_" + k] = rows[k][index]
        ok = d["valid"]
        for k in ("entry", "exit", "in_price", "out_price", "why", "net"):
            for prefix in ("", "stress_"):
                d[prefix + k] = np.full(
                    len(index), -1 if k in ("entry", "exit") else 0, rows[k].dtype
                )
        if ok.any():
            after = cut + PHASE
            trial = evaluate(
                x[after : after + WINDOW, cols[watch[ok]]], d["reference"][ok]
            )
            for k, a in trial.items():
                d[k][ok] = a
        records.append(d)
    if not records:
        raise ValueError("no warning records in the week")
    return dict(
        week=rows["week"],
        names=rows["names"],
        audited=np.asarray(audited),
        **{k: np.concatenate([d[k] for d in records]) for k in records[0]},
    )


def prepare(root: Path, first: int, stop: int):
    if not -5 <= first < stop <= STOP:
        raise ValueError("outside available history")
    archive = Archive(root / "raw")
    prev = current = None
    for w in range(first, stop):
        if w < FIRST:
            panel = root / "study"
            fit = root / ("fit_a8" if w < 52 else "fit_b8")
            context = root / "context8"
            ids, x = archive.window(w, extra=PHASE)
        else:
            panel, fit, context = (
                root / "extra8" / s for s in ("study", "fit", "context")
            )
            if prev is None:
                archive.buf = None
                prev = november(archive)
                current = december(root / "extra" / "daily", archive.names)
            offset = int(start(w - 1).timestamp()) // 300 - DECEMBER
            ids, x = window(archive.names, prev, current, None, offset, LENGTH + PHASE)
        rows = load_week(panel, w)
        if archive.names != tuple(rows["names"]):
            raise ValueError("unknown asset layout")
        obs = inputs(rows)
        raw = get_raw(fit, w, obs, context_hash(context)[0])
        p = {}
        for arm in ARMS:
            p[arm] = np.full(len(rows["asset"]), np.nan)
            p[arm][rows["eligible"]] = materialize(obs, raw, arm)[:, 0]
        record = warnings(rows, p, ids, x)
        safe_npz(root / "confirm9" / "watch" / weekfile(w), **record)
        print(
            w,
            monday(w),
            len(record["tick"]),
            int(record["chosen_all"].sum()),
            flush=True,
        )
        del ids, x, rows, obs, raw


def schedule(d, policy, enabled):
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    arm = "tape" if policy.startswith("tape_") else "all"
    if policy in ("gated", "tape_gated", "stress") and not enabled[arm]:
        return {}
    position = d["rank_" + arm]
    if policy in ("immediate", "delay"):
        use = (position > 0) & (position <= 2)
        if policy == "delay":
            use &= d["valid"]
    else:
        use = d["chosen_" + arm]
    when = 0 if policy == "immediate" else PHASE
    selected_rows = np.flatnonzero(use)
    ticks = d["tick"][selected_rows]
    events = {}
    for part in groups(ticks):
        take = selected_rows[part]
        if (
            len(take) > 2
            or (position[take] <= 0).any()
            or (when and not d["valid"][take].all())
        ):
            raise ValueError("unauthorized watch record")
        events[int(ticks[part.start]) + when] = take[
            np.argsort(position[take])
        ].tolist()
    return events


def initial(d):
    return {
        "asset": d["asset"],
        "names": d["names"],
        **{
            k.removeprefix("initial_"): a
            for k, a in d.items()
            if k.startswith("initial_")
        },
    }


OBSERVED = (
    "rank_all",
    "p_all",
    "rank_tape",
    "p_tape",
    "initial_reference",
    "initial_turnover",
    "breadth",
    "center",
    "valid",
    "previous",
    "current",
    "move",
    "low",
    "high",
    "reference",
    "turnover",
    "confirmed",
    "chosen_all",
    "chosen_tape",
)
OUTCOMES = (
    "early",
    "lead",
    "hit",
    "initial_net",
    "initial_why",
    "net",
    "why",
    "stress_net",
    "stress_why",
)


def export(f, w, d, stop, enabled):
    def scalar_value(x):
        if isinstance(x, (np.integer, np.bool_)):
            return int(x)
        return float(x) if np.isfinite(x) else ""

    for i, t in enumerate(d["tick"]):
        t = int(t)
        mature = w * WEEK + t + PHASE + WINDOW < stop * WEEK
        obs = [scalar_value(d[k][i]) for k in OBSERVED]
        real = [
            scalar_value(d[k][i]) if mature and (d["valid"][i] or j < 5) else ""
            for j, k in enumerate(OUTCOMES)
        ]
        f.writerow(
            [
                monday(w),
                stamp(w, t),
                stamp(w, t + PHASE),
                d["names"][d["asset"][i]],
                *obs,
                int(enabled["all"]),
                int(enabled["tape"]),
                int(mature),
                *real,
            ]
        )


def read_watch(root, w):
    d = read_npz(root / "confirm9" / "watch" / weekfile(w))
    n = len(d["tick"])
    if (
        int(d["week"]) != w
        or int(d["audited"]) != WEEK // STEP
        or any(
            len(v) != n for k, v in d.items() if k not in ("week", "names", "audited")
        )
        or np.any(d["tick"] % STEP)
        or np.any(d["tick"] < 0)
        or np.any(d["tick"] >= WEEK)
        or np.any(d["asset"] < 0)
        or np.any(d["asset"] >= len(d["names"]))
        or np.any((d["rank_all"] == 0) & (d["rank_tape"] == 0))
    ):
        raise ValueError("invalid watch or incomplete audit")
    for part in groups(d["tick"]):
        if np.any(np.diff(d["asset"][part]) <= 0):
            raise ValueError("duplicate pair")
        for arm in ARMS:
            r = d["rank_" + arm][part]
            ordered = np.flatnonzero(r)
            ordered = ordered[np.argsort(r[ordered])]
            np.testing.assert_array_equal(r[ordered], np.arange(1, len(ordered) + 1))
            chosen = ordered[d["confirmed"][part][ordered]][:2]
            np.testing.assert_array_equal(
                np.sort(chosen), np.flatnonzero(d["chosen_" + arm][part])
            )
    return d


def replay(root, first, stop):
    if (first, stop) not in RANGES:
        raise ValueError("only the declared periods may be evaluated")
    panel = root / "study" if first < FIRST else root / "extra8" / "study"
    out = root / "confirm9" / ("result_" + str(first))
    out.mkdir(parents=True, exist_ok=True)
    records: dict[str, list] = {key: [] for key in POLICIES}
    books = {
        k: Account(
            "stress" if k == "stress" else "full",
            first,
            stop,
            phase=0 if k == "immediate" else PHASE,
        )
        for k in POLICIES
    }
    history: dict[int, dict] = {}
    gates = []
    with compressed(out / "watch.csv.gz") as f:
        f.writerow(
            [
                "week",
                "warning",
                "decision",
                "asset",
                *OBSERVED,
                "gate_all",
                "gate_tape",
                "scored",
                *OUTCOMES,
            ]
        )
        for w in range(first - 5, stop):
            d = read_watch(root, w)
            if w >= first:
                prices = mark_data(panel, w)
                enabled = {}
                for arm in ARMS:
                    prev = {k: history[k][arm] for k in validation(w)}
                    g = gate(w, prev)
                    gates.append(
                        dict(
                            week=monday(w),
                            arm=arm,
                            **g,
                            from_week=monday(w - 5),
                            through=monday(w - 2),
                        )
                    )
                    enabled[arm] = g["enabled"]
                for policy, b in books.items():
                    plan = schedule(d, policy, enabled)
                    rows = initial(d) if policy == "immediate" else d
                    records[policy].append((w, rows, plan))
                    b.advance(w, rows, prices, plan)
                export(f, w, d, stop, enabled)
            history[w] = {arm: per_tick(d, arm) for arm in ARMS}
    totals = {k: b.totals() for k, b in books.items()}
    checks = {}
    for k, b in books.items():
        checks[k] = verify(panel, records[k], b, totals[k], first, stop)
        print(k, checks[k], flush=True)
    table(out / "gate.csv", gates)
    for field in ("orders", "trades", "weeks"):
        table(
            out / (field + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    coverage = {
        "instants": (stop - first) * (WEEK // STEP),
        "union": sum(len(d["tick"]) for _, d, _ in records["gated"]),
        "checked_delayed_paths": sum(
            2 * int(d["valid"].sum()) for _, d, _ in records["gated"]
        ),
    }
    for arm in ARMS:
        coverage["open_weeks_" + arm] = sum(
            g["enabled"] for g in gates if g["arm"] == arm
        )
    report = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "accounts": totals,
        "checks": checks,
        "coverage": coverage,
    }
    write(out / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.first, args.stop)
    else:
        replay(args.root, args.first, args.stop)
