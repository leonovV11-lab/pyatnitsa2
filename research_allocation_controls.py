"""Paired changes after a frozen selection. Never feed their returns back to the search."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from research_allocation_data import Rule, features, load, verify
from research_allocation_study import compare, locked, reference
from research_relay_study import digest, write


def variants(primary: Rule) -> dict[str, Rule]:
    variations = {
        "half_position": replace(primary, policy="trim"),
        "half_portfolio": replace(primary, policy="share"),
        "full_portfolio": replace(primary, policy="close"),
        "three": replace(primary, seats=3),
        "all_votes": replace(primary, method="all"),
        "two_votes": replace(primary, method="agree"),
        "busy": replace(primary, regime="active"),
        "cooling": replace(primary, regime="easing"),
        "full_mix": replace(primary, method="all", policy="share", seats=3),
    }
    distinct = {}
    for name, r in variations.items():
        if r != primary:
            distinct.setdefault(r, name)
    return {name: r for r, name in distinct.items()}


def controls(root: Path, out: Path):
    primary = locked(root, out)
    f = out / "final.json"
    original = json.loads(f.read_bytes())
    if (
        original["choice"] != digest(out / "choice.json")
        or original["bundle"] != asdict(primary)
        or original["data"]["test"] != verify(root, "test")
    ):
        raise ValueError("Frozen experiment changed")
    panel = load(root, "test")
    signal = features(panel, 2)
    limits = reference(panel)
    if limits != original["oracle"]["test"] or compare(
        panel, primary, signal, limits
    ) != {k: original["ledgers"][k] for k in ("base", "stress")}:
        raise ValueError("Cannot reproduce primary results")
    scenarios = {}
    models = variants(primary)
    for name, r in models.items():
        pair = compare(panel, r, signal, limits)
        scenarios[name] = pair["base"]
        scenarios[name + "_stress"] = pair["stress"]
    write(
        out / "controls.json",
        {
            "source": digest(f),
            "code": digest(Path(__file__)),
            "models": {k: asdict(r) for k, r in models.items()},
            "ledgers": scenarios,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    controls(args.data, args.out)
