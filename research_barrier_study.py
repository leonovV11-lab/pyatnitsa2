"""One-off local comparison of path-dependent OKX exits on fixed weekly samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_barrier_cash import CASES, replay
from research_barrier_data import BOUNDARIES, STAGES, Series, load, snapshots
from research_barrier_grid import EXITS, GRID, joined, screen
from research_barrier_mix import Basket, build_pool, mix
from research_barrier_signals import ENTRIES, FAMILIES, Candidates
from research_relay_cash import quality, select
from research_relay_mix import stats, training_ids
from research_relay_study import digest, sources, write
from research_spot_portfolio import midnight
from weekly_goal import WEEKLY_CONTINUATION_PERCENT


def protocol(root: Path) -> dict:
    names = ("data", "signals", "grid", "mix", "cash", "study")
    code = sources()
    for name in names:
        module = f"research_barrier_{name}"
        code[module] = digest(Path(__file__).with_name(module + ".py"))
    return {
        "code": code,
        "goal": WEEKLY_CONTINUATION_PERCENT,
        "data": snapshots(root, "development"),
        "boundaries": list(BOUNDARIES),
        "grid": GRID,
    }


def short_list(rows: np.ndarray, z: Candidates, panels: list[Series]) -> dict:
    n = sum(p.weeks for p in panels)
    if n != 208 or panels[0].first != midnight(BOUNDARIES[0]) or rows.shape != (GRID,):
        raise ValueError("Only the complete training grid is eligible")
    result = {
        "configs": stats(rows, n),
        "unique": len(np.unique(rows["digest"])),
        "nonempty": int((rows["entries"] > 0).sum()),
        "blown_base": int((rows["worst"] <= -1).sum()),
        "blown_stress": int((rows["s_worst"] <= -1).sum()),
    }
    result["timed"] = stats(rows[:: len(EXITS)], n)
    ids = training_ids(rows)
    result["usable"] = stats(rows[ids], n)
    pool = build_pool(rows, ids, n)
    result["pool"] = pool.tolist()
    family = (ids // len(EXITS) % ENTRIES) // (ENTRIES // len(FAMILIES))
    result["families"] = {name: stats(rows[ids[family == i]], n) for i, name in enumerate(FAMILIES)}
    finalists, result["combinations"] = mix(pool, z, panels, rows[pool])
    result["finalists"] = [b.describe() for b in finalists]
    return result


def development(root: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError("Use an empty output directory")
    write(run / "protocol.json", protocol(root))
    panels = load(root, "development")
    z = joined(panels)
    rows = screen(panels, z, run / "grid.npy")
    write(run / "train-results.json", short_list(rows, z, panels))
    write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})


def _locked(root: Path, run: Path) -> list[Basket]:
    source = run / "train-results.json"
    if json.loads((run / "protocol.json").read_bytes()) != protocol(root) or json.loads(
        (run / "short-list-lock.json").read_bytes()
    ) != {"digest": digest(source)}:
        raise ValueError("Protocol, inputs or shortlist changed")
    result = [Basket.decode(b) for b in json.loads(source.read_bytes())["finalists"]]
    if not 1 <= len(result) <= 64 or len(set(result)) != len(result):
        raise ValueError("Invalid shortlist")
    return result


def _choice(root: Path, run: Path, pool: list[Basket], cases: list[dict]) -> dict:
    if len(cases) != len(pool):
        raise ValueError("Incomplete validation")
    i = select("validation", cases)
    return {
        "index": i,
        "bundle": pool[i].describe(),
        "rank": [list(quality(c)) for c in cases],
        "data": snapshots(root, "validation"),
        "protocol": digest(run / "protocol.json"),
        "training": digest(run / "train-results.json"),
        "validation": digest(run / "validation.json"),
    }


def validate(root: Path, run: Path) -> None:
    pool = _locked(root, run)
    panels = load(root, "validation")
    z = joined(panels)
    cases = [{k: replay(panels, z, b, CASES[k]) for k in ("base", "stress")} for b in pool]
    write(run / "validation.json", {"ledgers": cases})
    write(run / "choice.json", _choice(root, run, pool, cases))


def frozen_choice(root: Path, run: Path) -> Basket:
    pool = _locked(root, run)
    record = json.loads((run / "choice.json").read_bytes())
    cases = json.loads((run / "validation.json").read_bytes())["ledgers"]
    if record != _choice(root, run, pool, cases):
        raise ValueError("Changed inputs or selection")
    return pool[record["index"]]


def final_test(root: Path, run: Path) -> None:
    chosen = frozen_choice(root, run)
    panels = load(root, "test")
    z = joined(panels)
    ledgers = {k: replay(panels, z, chosen, c) for k, c in CASES.items()}
    for k in ("base", "stress"):
        ledgers["timed_" + k] = replay(panels, z, chosen, CASES[k], timed=True)
    sensitivity = {}
    for s in sorted({t["symbol"] for t in ledgers["base"]["trades"]}):
        sensitivity[s] = replay(panels, z, chosen, CASES["base"], omit=frozenset({s}))["summary"]
    write(
        run / "final.json",
        {
            "choice": digest(run / "choice.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
            "data": snapshots(root, "test"),
            "bundle": chosen.describe(),
            "ledgers": ledgers,
            "leave_one_out": sensitivity,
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
