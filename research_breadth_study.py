"""Online peer models on an archived universe, without live API clients or order routing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_breadth_cash import Ledger
from research_breadth_data import (
    BAR,
    DATES,
    HISTORY,
    STAGES,
    WEEK,
    Frame,
    Q,
    load,
    manifest,
    reserved,
)
from research_breadth_features import context
from research_breadth_model import LENGTH, SIZES, Rolling
from research_breadth_search import (
    History,
    Orders,
    Portfolio,
    choose,
    diagnostic,
    settled,
    week,
)
from research_relay_cash import Cases, quality, select
from research_relay_study import digest, sources, write
from weekly_goal import WEEKLY_CONTINUATION_PERCENT, WEEKLY_PROFIT_TARGET

CONTROLS = 99
SEED = 20261219
PERIODS = ("development", "validation", "test")


def protocol(root: Path) -> dict:
    code = sources()
    for prefix, names in (
        ("barrier", ("data", "signals", "grid", "mix")),
        ("breadth", ("data", "features", "model", "search", "cash", "study")),
    ):
        for name in names:
            module = f"research_{prefix}_{name}"
            code[module] = digest(Path(__file__).with_name(module + ".py"))
    return {
        "code": code,
        "goal": WEEKLY_CONTINUATION_PERCENT,
        "data": manifest(root, "development"),
        "warm": manifest(root, "warm"),
        "calendar": list(DATES),
    }


def _warm(root: Path, i: int) -> Rolling:
    p = load(root, i)
    if p.weeks < LENGTH:
        raise ValueError("Incomplete history")
    state = Rolling()
    for w in range(p.weeks - LENGTH, p.weeks):
        core = context(p, w, True)
        state.observe(p.first + w * WEEK * BAR, settled(p, w, core))
    return state


def walk(root: Path, period: str):
    """Emit each week's decisions before processing that week's investment outcomes."""
    if period not in PERIODS:
        raise ValueError("Invalid stage")
    ids = STAGES[period]
    state = _warm(root, ids[0] - 1)
    for i in ids:
        p = load(root, i)
        for w in range(p.weeks):
            stamp = p.first + w * WEEK * BAR
            models = state.before(stamp)
            core = context(p, w, True)
            targets = {"core": week(p, w, models, "core", core)}
            if period == "test":
                market = context(p, w, False)
                for mode in ("all", "reserved"):
                    targets[mode] = week(p, w, models, mode, market)
            yield p, w, targets
            state.observe(stamp, settled(p, w, core))
        print("Completed", DATES[i], p.weeks, "weeks", flush=True)


def strata(p: Frame, w: int, z: Orders) -> list[list[np.ndarray]]:
    """One-based IDs in five roughly equal bands of turnover known at decision time."""
    buckets = []
    for t, valid in enumerate(z.valid):
        ids = np.flatnonzero(valid)
        sizes = p.x[HISTORY + w * WEEK + t - 1, ids, Q]
        ranked = ids[np.argsort(sizes, kind="stable")] + 1
        buckets.append([x for x in np.array_split(ranked, 5) if len(x)])
    return buckets


def shuffled(z: Orders, buckets: list[list[np.ndarray]], rng: np.random.Generator) -> Orders:
    clock = np.arange(WEEK)
    m = np.zeros((WEEK, z.valid.shape[1] + 1), dtype=np.uint16)
    for t, groups in enumerate(buckets):
        for ids in groups:
            m[t, ids] = rng.permutation(ids)
    orders = {h: m[clock[:, None, None, None], picks] for h, picks in z.orders.items()}
    return Orders(z.valid, z.regimes, orders)


def development(root: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError("Use a new directory")
    write(run / "protocol.json", protocol(root))
    history = History(208)
    lengths = []
    for p, w, z in walk(root, "development"):
        if not w:
            lengths.append(p.weeks)
        history.append(p, w, z["core"])
    write(run / "train-results.json", choose(history, np.cumsum([0, *lengths])))
    write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})


def _locked(root: Path, run: Path) -> list[Portfolio]:
    source = run / "train-results.json"
    if json.loads((run / "protocol.json").read_bytes()) != protocol(root) or json.loads(
        (run / "short-list-lock.json").read_bytes()
    ) != {"digest": digest(source)}:
        raise ValueError("Different context, code or shortlist")
    pool = [Portfolio.decode(d) for d in json.loads(source.read_bytes())["finalists"]]
    if not 1 <= len(pool) <= 64 or len(set(pool)) != len(pool):
        raise ValueError("Invalid shortlist")
    return pool


def _choice(root: Path, run: Path, pool: list[Portfolio], cases: list[dict]) -> dict:
    if len(cases) != len(pool):
        raise ValueError("Incomplete evaluation")
    index = select("validation", cases)
    return {
        "index": index,
        "bundle": pool[index].describe(),
        "rank": [list(quality(c)) for c in cases],
        "data": manifest(root, "validation"),
        "protocol": digest(run / "protocol.json"),
        "training": digest(run / "train-results.json"),
        "validation": digest(run / "validation.json"),
    }


def validate(root: Path, run: Path) -> None:
    pool = _locked(root, run)
    books = [{k: Ledger(b, k) for k in ("base", "stress")} for b in pool]
    for p, w, order in walk(root, "validation"):
        for pair in books:
            for book in pair.values():
                book.append(p, w, order["core"])
    cases = [{k: b.finish() for k, b in pair.items()} for pair in books]
    write(run / "validation.json", {"ledgers": cases})
    write(run / "choice.json", _choice(root, run, pool, cases))


def frozen_choice(root: Path, run: Path) -> Portfolio:
    pool = _locked(root, run)
    record = json.loads((run / "choice.json").read_bytes())
    cases = json.loads((run / "validation.json").read_bytes())["ledgers"]
    if record != _choice(root, run, pool, cases):
        raise ValueError("Unexpected selection, data or summaries")
    return pool[record["index"]]


def generators() -> list[np.random.Generator]:
    return [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(CONTROLS)]


def controls(z: Orders, buckets: list[list[np.ndarray]], streams: list[np.random.Generator]):
    # Each control owns its stream, including when a later tick has fewer tradable names.
    for stream in streams:
        yield shuffled(z, buckets, stream)


def final_test(root: Path, run: Path) -> None:
    chosen = frozen_choice(root, run)
    books = {k: Ledger(chosen, k) for k in Cases}
    split = {mode: {k: Ledger(chosen, k) for k in ("base", "stress")} for mode in ("core", "reserved")}
    placebo = [Ledger(chosen, "base") for _ in range(CONTROLS)]
    streams = generators()
    oracle = []
    coverage = []
    for p, w, targets in walk(root, "test"):
        all_names = targets["all"]
        for book in books.values():
            book.append(p, w, all_names)
        for mode, group in split.items():
            for book in group.values():
                book.append(p, w, targets[mode])
        oracle.append(diagnostic(p, w, all_names))
        buckets = strata(p, w, all_names)
        for book, orders in zip(placebo, controls(all_names, buckets, streams), strict=True):
            book.append(p, w, orders)
        coverage.append({k: int(q.valid.any(axis=0).sum()) for k, q in targets.items()})
    out = {m: {k: b.finish() for k, b in pair.items()} for m, pair in split.items()}
    for mode, cases in out.items():
        for ledger in cases.values():
            if any(reserved(t["symbol"]) != (mode == "reserved") for t in ledger["trades"]):
                raise ValueError("Invalid test subset")
    base = {k: b.finish() for k, b in books.items()}
    summaries = [b.finish()["summary"] for b in placebo]
    hits = (np.array(oracle) >= 1.0 + float(WEEKLY_PROFIT_TARGET)).sum(axis=0)
    write(
        run / "final.json",
        {
            "choice": digest(run / "choice.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
            "data": manifest(root, "test"),
            "bundle": chosen.describe(),
            "ledgers": base,
            "subsets": out,
            "seed": SEED,
            "placebo": summaries,
            "eligible": coverage,
            "oracle": {"seats": list(SIZES), "hits": hits.tolist(), "factors": oracle},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"development": development, "validation": validate, "test": final_test}
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    steps[args.period](args.data, args.run)


if __name__ == "__main__":
    main()
