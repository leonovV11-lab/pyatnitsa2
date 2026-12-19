"""Public settled-funding indicators for spot-only replay with frozen out-of-sample controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_barrier_mix import portfolios
from research_breadth_cash import Ledger
from research_breadth_data import BAR, DATES, WEEK, Frame, midnight, reserved
from research_breadth_data import digest as file_hash
from research_breadth_data import load as load_spot
from research_breadth_model import SCHEDULES
from research_breadth_search import (
    History,
    Orders,
    Portfolio,
    Rule,
    eligible_ids,
    portfolio_pool,
)
from research_breadth_study import controls, generators, strata
from research_funding_data import STAGES, load, project, snapshot
from research_funding_signals import decode, describe, orders, spot
from research_relay_cash import Cases, quality, select
from research_relay_mix import stats
from research_relay_study import digest, sources, write
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

SEED = 19122026
COMPARISONS = ("spot", "matched", "opposite", "late")
SUBSETS = ("core", "reserved", *COMPARISONS)


def market(root: Path) -> Path:
    return root.resolve().parent.parent / "breadth" / "data"


def manifest(root: Path, period: str) -> dict:
    result = {}
    if period not in STAGES:
        raise ValueError("Invalid stage")
    for i in STAGES[period]:
        f = market(root) / f"history{i}.npz"
        sha = file_hash(f)
        if json.loads(f.with_suffix(".json").read_bytes())["sha"] != sha:
            raise ValueError("Changed spot data")
        result[f.name] = sha
        result[f"rates{i}.npz"] = snapshot(root, i)
    return result


def protocol(root: Path) -> dict:
    code = sources()
    for prefix, names in (
        ("barrier", ("data", "signals", "grid", "mix")),
        ("breadth", ("data", "features", "model", "search", "cash", "study")),
        ("funding", ("data", "signals", "study")),
    ):
        for suffix in names:
            module = f"research_{prefix}_{suffix}"
            code[module] = digest(Path(__file__).with_name(module + ".py"))
    return {
        "code": code,
        "calendar": list(DATES[2:]),
        "goal": WEEKLY_CONTINUATION_PERCENT,
        "data": manifest(root, "development"),
        "rate_lags": [1, 13],
    }


def targets(
    p: Frame, w: int, values: np.ndarray, late: np.ndarray | None
) -> dict[str, Orders]:
    out = {"core": orders(spot(p, w, "core"), values)}
    if late is not None:
        full = spot(p, w)
        out["all"] = orders(full, values)
        out["reserved"] = orders(spot(p, w, "reserved"), values)
        for k in COMPARISONS:
            out[k] = orders(full, late) if k == "late" else orders(full, values, k)
    return out


def walk(root: Path, period: str):
    if period not in STAGES:
        raise ValueError("Invalid period")
    for i in STAGES[period]:
        p = load_spot(market(root), i)
        archive = load(root, i)
        if (
            archive.first != p.first
            or archive.end != p.first + p.weeks * WEEK * BAR
            or p.names != archive.names
        ):
            raise ValueError("Rates and cash data have different dates or identifiers")
        values = project(archive, 1)
        slow = project(archive, 13) if period == "test" else None
        for w in range(p.weeks):
            block = slice(w * WEEK, (w + 1) * WEEK)
            week = values[block]
            selection = targets(p, w, week, None if slow is None else slow[block])
            valid = selection["all" if "all" in selection else "core"].valid
            extra = {
                "eligible": int(valid.any(axis=0).sum()),
                "slots": int(valid.sum()),
                "without_mark": int((valid & np.isnan(week[:, :, 3])).sum()),
                "negative": int((valid & (week[:, :, 0] < 0)).sum()),
            }
            if "all" in selection:
                extra["spot"] = int(selection["spot"].valid.sum())
            yield p, w, selection, extra
        print("Completed", DATES[i], p.weeks, "weeks", flush=True)


def choose(history: History, years: np.ndarray) -> dict:
    if (
        history.first != midnight(DATES[2])
        or history.done != 156
        or years.tolist() != [0, 52, 104, 156]
    ):
        raise ValueError("Only the three registered development years may be searched")
    rows = history.records(years)
    n = history.done
    ids = portfolio_pool(rows, n)
    shortlisted, records = portfolios(
        ids,
        history.base[ids],
        history.stress[ids],
        history.count[ids] > 0,
        history.regimes,
        years,
        rows[ids],
    )
    return {
        "configs": stats(rows, n),
        "unique": len(np.unique(rows["digest"])),
        "usable": stats(rows[eligible_ids(rows)], n),
        "any_writeoff": int(rows["written_off"].sum()),
        "pool": ids.tolist(),
        "combinations": records,
        "finalists": [describe(Portfolio(k, m)) for k, m in shortlisted],
    }


def development(root: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError("Use a new directory")
    write(run / "protocol.json", protocol(root))
    history = History(156)
    lengths = []
    for p, w, group, _ in walk(root, "development"):
        if not w:
            lengths.append(p.weeks)
        history.append(p, w, group["core"])
    write(run / "train-results.json", choose(history, np.cumsum([0, *lengths])))
    write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})


def locked(root: Path, run: Path) -> list[Portfolio]:
    file = run / "train-results.json"
    if json.loads((run / "protocol.json").read_bytes()) != protocol(root) or json.loads(
        (run / "short-list-lock.json").read_bytes()
    ) != {"digest": digest(file)}:
        raise ValueError("Changed context or shortlist")
    pool = [decode(p) for p in json.loads(file.read_bytes())["finalists"]]
    if not 1 <= len(pool) <= 64 or len(set(pool)) != len(pool):
        raise ValueError("Bad shortlist")
    return pool


def choice(root: Path, run: Path, pool: list[Portfolio], cases: list[dict]) -> dict:
    if len(cases) != len(pool):
        raise ValueError("Incomplete evaluation")
    idx = select("validation", cases)
    return {
        "index": idx,
        "bundle": describe(pool[idx]),
        "rank": [list(quality(c)) for c in cases],
        "protocol": digest(run / "protocol.json"),
        "training": digest(run / "train-results.json"),
        "validation": digest(run / "validation.json"),
        "data": manifest(root, "validation"),
    }


def validate(root: Path, run: Path) -> None:
    pool = locked(root, run)
    books = [{k: Ledger(b, k) for k in ("base", "stress")} for b in pool]
    for p, w, group, _ in walk(root, "validation"):
        for pair in books:
            for book in pair.values():
                book.append(p, w, group["core"])
    cases = [{k: b.finish() for k, b in pair.items()} for pair in books]
    write(run / "validation.json", {"ledgers": cases})
    write(run / "choice.json", choice(root, run, pool, cases))


def frozen_choice(root: Path, run: Path) -> Portfolio:
    pool = locked(root, run)
    record = json.loads((run / "choice.json").read_bytes())
    cases = json.loads((run / "validation.json").read_bytes())["ledgers"]
    if record != choice(root, run, pool, cases):
        raise ValueError("Changed winner, dates or validation summaries")
    return pool[record["index"]]


def paired(main: dict, other: dict) -> dict:
    """Descriptive differences, with identical contiguous four-week blocks for both variants."""
    times = [w["start"] for w in main["weeks"]]
    n = len(times)
    if (
        n < 4
        or times != [w["start"] for w in other["weeks"]]
        or times != [times[0] + i * WEEK * BAR for i in range(n)]
    ):
        raise ValueError("Expected the same complete consecutive weeks")
    returns = 1 + np.array([[w["ratio"] for w in b["weeks"]] for b in (main, other)])
    if not np.isfinite(returns).all() or np.any(returns < 0):
        raise ValueError("Unexpected capital")
    rng = np.random.default_rng(SEED)
    start = rng.integers(0, n, (10000, (n + 3) // 4, 1))
    idx = ((start + np.arange(4)) % n).reshape(len(start), -1)[:, :n]
    a, b = returns.prod(axis=1) ** (1 / n)
    first, second = np.prod(returns[:, idx], axis=-1) ** (1 / n)
    return {
        "difference": float(a - b),
        "quartet": np.quantile(first - second, [0.025, 0.5, 0.975]).tolist(),
    }


Identity = tuple[int, int, int]


def identities(portfolio: Portfolio, z: Orders) -> set[Identity]:
    """Distinct chosen names per funded rule and slot before any subsequent price is known."""
    result = set()
    for code, weight in zip(
        portfolio.members, portfolio.fractions(*z.regimes), strict=True
    ):
        if not weight:
            continue
        r = Rule.decode(code)
        for t in SCHEDULES[r.schedule][2]:
            result.update((code, t, int(s)) for s in r.picks(z, t) if s)
    return result


def exchanged(original: set[Identity], altered: set[Identity]) -> int:
    if len(original) != len(altered):
        raise ValueError("A control changed the number of picks")
    return len(original - altered)


def final_test(root: Path, run: Path) -> None:
    winner = frozen_choice(root, run)
    books = {k: Ledger(winner, k) for k in Cases}
    groups = {v: {k: Ledger(winner, k) for k in ("base", "stress")} for v in SUBSETS}
    streams = generators()
    placebo = [Ledger(winner, "base") for _ in streams]
    coverage = []
    opportunities = 0
    replacements = [0] * len(streams)
    for p, w, z, extra in walk(root, "test"):
        for book in books.values():
            book.append(p, w, z["all"])
        for mode, duo in groups.items():
            for book in duo.values():
                book.append(p, w, z[mode])
        ref = z["all"]
        marked = identities(winner, ref)
        opportunities += len(marked)
        for i, (book, z_swap) in enumerate(
            zip(placebo, controls(ref, strata(p, w, ref), streams), strict=True)
        ):
            replacements[i] += exchanged(marked, identities(winner, z_swap))
            book.append(p, w, z_swap)
        coverage.append(extra)
    base = {k: b.finish() for k, b in books.items()}
    out = {v: {k: b.finish() for k, b in pair.items()} for v, pair in groups.items()}
    for mode in ("core", "reserved"):
        for ledger in out[mode].values():
            if any(
                reserved(t["symbol"]) != (mode == "reserved") for t in ledger["trades"]
            ):
                raise ValueError("Invalid asset split")
    changes = {k: paired(base["base"], out[k]["base"]) for k in COMPARISONS}
    write(
        run / "final.json",
        {
            "bundle": describe(winner),
            "choice": digest(run / "choice.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
            "data": manifest(root, "test"),
            "ledgers": base,
            "subsets": out,
            "eligible": coverage,
            "opportunities": opportunities,
            "replacements": replacements,
            "placebo": [b.finish()["summary"] for b in placebo],
            "sensitivity": changes,
            "block_seed": SEED,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"development": development, "validation": validate, "test": final_test}
    parser.add_argument("period", choices=STAGES)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    steps[args.period](args.data, args.run)


if __name__ == "__main__":
    main()
