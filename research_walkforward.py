"""Compare offline models with staying in cash using only complete past days."""

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

from research_session import BUDGET

DAY = 86400
HISTORY = 14
MSK = timezone(timedelta(hours=3))
SCENARIOS = ("base", "stress", "volume")


def _past_results(days: Sequence[dict], now: int) -> list[float]:
    if len(days) != HISTORY:
        raise ValueError("Expected two complete weeks")
    values = []
    for i, row in enumerate(days):
        end = now - (HISTORY - i - 1) * DAY
        if row["start"] != end - DAY or row["end"] != end:
            raise ValueError("Gaps, future data or incomplete days in history")
        # Do not credit unrealized gains. Include losses on marked positions.
        marks = [float(mark["net"]) for mark in row["marks"]]
        realized = float(row["realized"])
        if not all(map(math.isfinite, [realized, *marks])) or not math.isclose(
            realized + math.fsum(marks), row["net"], abs_tol=1e-7
        ):
            raise ValueError("Unreconciled result")
        values.append(realized + math.fsum(min(0.0, x) for x in marks))
    return values


def choose(history: Mapping[str, Mapping[str, Sequence[dict]]], now: int) -> tuple[str, str, float]:
    """Compare the recent winner to a rule requiring evidence in three scenarios."""
    if not history or "cash" in history:
        raise ValueError("Expected named models")
    raw: dict[str, float] = {}
    robust: dict[str, float] = {}
    for model, records in history.items():
        base, stress, volume = (_past_results(records[key], now) for key in SCENARIOS)
        raw[model] = math.fsum(base)
        robust[model] = min(raw[model] - max(base), math.fsum(stress), math.fsum(volume))
    recent = max(sorted(raw), key=raw.__getitem__)
    leader = max(sorted(robust), key=robust.__getitem__)
    score = robust[leader]
    return recent, leader if score > 0 else "cash", score


def walk(models: Mapping[str, dict]) -> Iterator[dict]:
    """Read the selected day's outcome only after making the choice."""
    suffix = "_base_24"
    names = sorted(k.removesuffix(suffix) for k in models if k.endswith(suffix))
    scenarios = {name: {s: models[f"{name}_{s}_24"]["windows"] for s in SCENARIOS} for name in names}
    sizes = {len(rows) for records in scenarios.values() for rows in records.values()}
    if len(sizes) != 1 or min(sizes) <= HISTORY:
        raise ValueError("Expected aligned daily scenarios and more than two weeks")
    first = scenarios[names[0]]["base"][0]["start"]
    for i in range(HISTORY, min(sizes)):
        now = first + i * DAY
        past = {model: {s: rows[i-HISTORY:i] for s, rows in records.items()}
                for model, records in scenarios.items()}
        recent, selected, score = choose(past, now)
        result = {"date_msk": datetime.fromtimestamp(now, MSK).date().isoformat(),
                  "recent": recent, "selected": selected, "min_past_net": score}
        for key, name in (("recent", recent), ("selected", selected)):
            row = scenarios[name]["base"][i] if name != "cash" else None
            if row and (row["start"] != now or row["end"] != now + DAY or not math.isfinite(row["net"])):
                raise ValueError("Invalid evaluation day")
            result[key + "_pct"] = 100 * row["net"] / float(BUDGET) if row else 0.0
            result[key + "_entries"] = row["entries"] if row else 0
        yield result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Local study results.json")
    args = parser.parse_args()
    rows = list(walk(json.loads(args.results.read_bytes())["models"]))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
