"""Cross-sectional downside shocks in the offline virtual accounts only."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_launch_adaptive_verify import require
from research_launch_day_source import origin
from research_launch_day_study import file_hash
from research_launch_lag_source import DATES as ORIGINAL
from research_launch_lag_source import SOURCES, history, periods
from research_launch_lag_study import Experiment, replay
from research_launch_shock_features import CUTS, FIELDS, HOLD, KINDS, Selection, scan
from research_launch_universe_cash import SHOCK

DATES = {
    "spring": (origin("2024-05-01"), origin("2024-07-21")),
    **ORIGINAL,
    "case": (origin("2026-12-30"), origin("2026-12-31")),
}


def sources_for(series):
    require(series in DATES, "unregistered series")
    if series == "case":
        return ("next", "video")
    if series == "spring":
        return ("spring",)
    return periods(series)


def simulate(path, series, names, start, stop, stream, pins):
    require(DATES.get(series) == (start, stop), "wrong shock horizon")
    rules = Experiment(
        "shock", tuple(DATES), tuple(SHOCK), KINDS, HOLD, CUTS, FIELDS, Selection, scan
    )
    return replay(path, series, names, start, stop, stream, pins, rules)


def run(series, sources, out):
    parts = sources_for(series)
    names, start, stop, stream = history(parts, sources, *DATES[series])
    return simulate(
        out, series, names, start, stop, stream, {s: a[1] for s, a in sources.items()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=DATES)
    parser.add_argument("output", type=Path)
    for k in (*SOURCES, "spring", "video"):
        parser.add_argument("--" + k, nargs=2, metavar=("FOLDER", "SHA256"))
    args = parser.parse_args()
    sources = {}
    for k in (*SOURCES, "spring", "video"):
        parts = getattr(args, k)
        if parts:
            sources[k] = (Path(parts[0]), parts[1])
    s = run(args.series, sources, args.output)
    print(file_hash(args.output / "summary.json"))
    for name, q in s["accounts"].items():
        print(name, q["bought"], q["won"], q["hit"], q["days"], q["net"], q["worst"])


if __name__ == "__main__":
    main()
