"""Exploratory past-only selection on completed weekly spot replays."""

import math
from collections.abc import Mapping, Sequence

from research_weekly import WEEK

HISTORY = 26
RULES = ("relative", "rebound")


def _score(rows: Sequence[dict], monday: int) -> float | None:
    if len(rows) != HISTORY:
        raise ValueError("Expected 26 consecutive completed weeks")
    values = []
    for i, row in enumerate(rows):
        if row["start"] != monday - (HISTORY - i) * WEEK:
            raise ValueError("History contains a gap or an unfinished week")
        if not math.isfinite(row["return_pct"]):
            raise ValueError("Invalid history")
        values.append(row["return_pct"])
    if any(w["thin"] or w["marks"] for w in rows):
        return None
    return (math.fsum(values) - max(values)) / (HISTORY - 1)


def choose(history: Mapping[str, Sequence[dict]], monday: int) -> str:
    """Require positive net without the best week under both cost assumptions."""
    scores = {"cash": 0.0}
    for name in RULES:
        regular = _score(history[name + "_base"], monday)
        stress = _score(history[name + "_stress"], monday)
        if regular is not None and stress is not None:
            scores[name] = min(regular, stress)
    return max(scores, key=scores.__getitem__)


def replay_choice(models: Mapping[str, dict]) -> list[dict]:
    scenarios = {name + "_" + case: models[name + "_" + case]["windows"]
                 for name in RULES for case in ("base", "stress")}
    sizes = {len(rows) for rows in scenarios.values()}
    if len(sizes) != 1 or min(sizes) <= HISTORY:
        raise ValueError("Insufficient or mismatched samples")
    start = scenarios["relative_base"][0]["start"]
    output = []
    for i in range(HISTORY, min(sizes)):
        monday = start + i * WEEK
        history = {key: items[i-HISTORY:i] for key, items in scenarios.items()}
        selected = choose(history, monday)
        item = {"start": monday, "selected": selected}
        for case in ("base", "stress"):
            if selected == "cash":
                item[case] = {"return_pct": 0.0, "entries": 0, "hit": False, "thin": 0, "marks": 0}
            else:
                row = scenarios[selected + "_" + case][i]
                if row["start"] != monday or not math.isfinite(row["return_pct"]):
                    raise ValueError("Invalid evaluation week")
                item[case] = {k: row[k] for k in ("return_pct", "entries", "hit", "thin", "marks")}
        output.append(item)
    return output
