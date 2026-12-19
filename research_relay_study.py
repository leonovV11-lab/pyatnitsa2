"""One-off offline study. Development, validation and final test are separate CLI steps."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research_relay_cash import Cases, quality, replay, select
from research_relay_data import HOUR, WEEK, Panel, read
from research_relay_features import FAMILIES, SCORES
from research_relay_grid import Choices, Rule, choose, screen
from research_relay_mix import Bundle, build_pool, mix, stats, training_ids
from research_spot_portfolio import midnight
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

BOUNDARIES = (
    "2021-01-04",
    "2022-01-03",
    "2023-01-02",
    "2024-01-01",
    "2024-12-30",
    "2025-12-29",
    "2026-12-14",
)


def stage(period: str) -> tuple[int, ...]:
    ranges = {"development": (0, 1, 2), "validation": (3,), "test": (4, 5)}
    if period not in ranges:
        raise ValueError("Unregistered sample")
    return ranges[period]


def write(path: Path, value: dict) -> None:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2).encode()
    with path.open("xb") as file:
        file.write(data)


def digest(path: Path) -> str:
    if path.suffix == ".py":
        return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root: Path, years: tuple[int, ...]) -> dict:
    expected = {}
    for year in years:
        path = root / f"y{year}.npz"
        sha = json.loads(path.with_suffix(".json").read_bytes())["sha"]
        if digest(path) != sha:
            raise ValueError("Hourly snapshot has changed")
        expected[path.name] = sha
    return expected


def sources() -> dict:
    names = (
        "weekly_goal",
        "research_spot_portfolio",
        "research_relay_data",
        "research_relay_features",
        "research_relay_grid",
        "research_relay_mix",
        "research_relay_cash",
        "research_relay_study",
    )
    return {n: digest(Path(__file__).with_name(n + ".py")) for n in names}


def decode(doc: dict) -> Bundle:
    b = Bundle(doc["method"], tuple(item["code"] for item in doc["members"]))
    if b.describe() != doc:
        raise ValueError("A rule no longer matches the original description")
    return b


def load(root: Path, period: str) -> list[Panel]:
    years = stage(period)
    manifest(root, years)
    result = []
    for year in years:
        p = read(root / f"y{year}.npz")
        if (
            p.first != midnight(BOUNDARIES[year])
            or len(p.symbols) != 20
            or p.first + p.weeks * WEEK * HOUR != midnight(BOUNDARIES[year + 1])
        ):
            raise ValueError("Snapshot outside its registered period")
        result.append(p)
    return result


def short_list(rows: np.ndarray, z: Choices, panels: list[Panel]) -> dict:
    n = sum(p.weeks for p in panels)
    if n != 156 or panels[0].first != midnight(BOUNDARIES[0]):
        raise ValueError("Only development data may be searched")
    result = {
        "configs": stats(rows, n),
        "unique": len(np.unique(rows["digest"])),
        "nonempty": int((rows["entries"] > 0).sum()),
        "blown_base": int((rows["worst"] <= -1).sum()),
        "blown_stress": int((rows["s_worst"] <= -1).sum()),
    }
    ids = training_ids(rows)
    result["usable"] = stats(rows[ids], n)
    pool = build_pool(rows, ids, n)
    result["pool"] = pool.tolist()
    families = (ids % SCORES) // (SCORES // len(FAMILIES))
    result["families"] = {name: stats(rows[ids[families == i]], n) for i, name in enumerate(FAMILIES)}
    finalists, result["combinations"] = mix(pool, z, panels, rows[pool])
    result["finalists"] = [b.describe() for b in finalists]
    result["source"] = digest(Path(__file__).with_name("research_relay_mix.py"))
    return result


def development(root: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    if (run / "grid.npy").exists() or (run / "train-results.json").exists():
        raise FileExistsError("Use a new directory for the study")
    write(
        run / "protocol.json",
        {
            "data": manifest(root, stage("development")),
            "code": sources(),
            "goal": WEEKLY_CONTINUATION_PERCENT,
        },
    )
    panels = load(root, "development")
    z = choose(panels, np.arange(SCORES))
    rows = screen(panels, z, run / "grid.npy")
    write(run / "train-results.json", short_list(rows, z, panels))
    write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})


def predictions(panels: list[Panel], bundles: list[Bundle]) -> Choices:
    return choose(panels, np.array(sorted({Rule.decode(code).score for b in bundles for code in b.members})))


def validate(root: Path, run: Path) -> None:
    protocol = json.loads((run / "protocol.json").read_bytes())
    if (
        protocol["code"] != sources()
        or protocol["goal"] != WEEKLY_CONTINUATION_PERCENT
        or protocol["data"] != manifest(root, stage("development"))
    ):
        raise ValueError("Development protocol changed")
    path = run / "train-results.json"
    if digest(path) != json.loads((run / "short-list-lock.json").read_bytes())["digest"]:
        raise ValueError("Candidate list changed")
    frozen = json.loads(path.read_bytes())
    finalists = [decode(b) for b in frozen["finalists"]]
    if len(finalists) > 64 or len(set(finalists)) != len(finalists) or not finalists:
        raise ValueError("Invalid shortlist")
    panels = load(root, "validation")
    z = predictions(panels, finalists)
    cases = [{key: replay(panels, z, b, Cases[key]) for key in ("base", "stress")} for b in finalists]
    best = select("validation", cases)
    write(run / "validation.json", {"ledgers": cases})
    write(
        run / "choice.json",
        {
            "index": best,
            "bundle": finalists[best].describe(),
            "quality": quality(cases[best]),
            "rank": [quality(pair) for pair in cases],
            "source": sources(),
            "data": manifest(root, stage("validation")),
            "training": digest(path),
            "validation": digest(run / "validation.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
        },
    )


def frozen_choice(root: Path, run: Path) -> Bundle:
    record = json.loads((run / "choice.json").read_bytes())
    source = run / "train-results.json"
    validation = run / "validation.json"
    if (
        record["source"] != sources()
        or record["data"] != manifest(root, stage("validation"))
        or record["training"] != digest(source)
        or record["validation"] != digest(validation)
        or record["goal"] != WEEKLY_CONTINUATION_PERCENT
    ):
        raise ValueError("Finalist, evaluation code or data changed")
    pool = json.loads(source.read_bytes())["finalists"]
    index = select("validation", json.loads(validation.read_bytes())["ledgers"])
    if index != record["index"] or pool[index] != record["bundle"]:
        raise ValueError("Different selection")
    return decode(record["bundle"])


def final_test(root: Path, run: Path) -> None:
    picked = frozen_choice(root, run)
    panels = load(root, "test")
    z = predictions(panels, [picked])
    ledgers = {name: replay(panels, z, picked, v) for name, v in Cases.items()}
    leave_one_out = {}
    for symbol in sorted({t["symbol"] for t in ledgers["base"]["trades"]}):
        leave_one_out[symbol] = replay(panels, z, picked, Cases["base"], omit=frozenset({symbol}))["summary"]
    write(
        run / "final.json",
        {
            "choice": digest(run / "choice.json"),
            "goal": WEEKLY_CONTINUATION_PERCENT,
            "data": manifest(root, stage("test")),
            "bundle": picked.describe(),
            "ledgers": ledgers,
            "leave_one_out": leave_one_out,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"development": development, "validation": validate, "test": final_test}
    parser.add_argument("period", choices=steps)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    steps[args.period](args.data, args.run)


if __name__ == "__main__":
    main()
