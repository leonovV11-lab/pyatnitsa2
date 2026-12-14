"""Audit shadow observations from a standalone SQLite backup, with no network or writes."""

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from statistics import fmean

from early_strategy import STRATEGY

# Old samples can be inspected, but never mixed with the corrected model.
MODEL = STRATEGY
MODELS = ("early_pressure_v1", MODEL)
HORIZON_SECONDS = 7200
EXIT_GRACE_SECONDS = 180


def utc_timestamp(day):
    return int(datetime.combine(day, time.min, tzinfo=timezone.utc).timestamp())


def read_snapshot(path, start, end, model=MODEL):
    """Only read fields needed for aggregate diagnostics, not raw payloads."""
    path = Path(path).resolve(strict=True)
    if Path(str(path) + "-wal").exists() or Path(str(path) + "-shm").exists():
        raise ValueError("Use a standalone SQLite backup, not a database with WAL sidecars")
    uri = path.as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return db.execute(
            """SELECT observed, decision, entry, settled, net FROM early_observations
               WHERE model = ? AND observed >= ? AND observed < ?
               ORDER BY observed, symbol, boundary""",
            (model, utc_timestamp(start), utc_timestamp(end)),
        ).fetchall()


def summarize(rows, start, end, model=MODEL):
    cutoff = utc_timestamp(end)
    days = defaultdict(list)
    counts = Counter()
    decisions = Counter()
    observed_days = set()
    for observed, decision, entry, settled, net in rows:
        day = datetime.fromtimestamp(observed, timezone.utc).date()
        if not start <= day < end:
            continue
        observed_days.add(day)
        decisions[decision] += 1
        counts["observed"] += 1
        if entry is None:
            counts["no_entry_quote"] += 1
        elif settled is None or settled >= cutoff:
            label = "not_due" if observed + HORIZON_SECONDS + EXIT_GRACE_SECONDS >= cutoff else "overdue"
            counts[label] += 1
        elif settled < observed + HORIZON_SECONDS or not math.isfinite(settled):
            counts["invalid"] += 1
        elif net is None:
            counts["missing_exit"] += 1
        elif not math.isfinite(net) or net < -1:
            counts["invalid"] += 1
        else:
            counts["usable_markouts"] += 1
            days[day].append(net)
    rates = [fmean(values) for values in days.values()]
    return {
        "mode": "shadow_diagnostic_not_portfolio",
        "model": model,
        "from_utc_inclusive": start.isoformat(),
        "to_utc_exclusive": end.isoformat(),
        "calendar_days": (end - start).days,
        "observed_days": len(observed_days),
        "days_with_measured_outcomes": len(rates),
        "counts": {key: counts[key] for key in
                   ("observed", "no_entry_quote", "not_due", "overdue", "invalid",
                    "missing_exit", "usable_markouts")},
        "decisions": dict(sorted(decisions.items())),
        "equal_day_weight_mean_markout_pct": round(fmean(rates) * 100, 6) if rates else None,
        "daily_target_assessed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--from-date", type=date.fromisoformat, required=True)
    parser.add_argument("--until-date", type=date.fromisoformat, required=True)
    parser.add_argument("--model", default=MODEL, choices=MODELS)
    args = parser.parse_args()
    start, end = args.from_date, args.until_date
    if not timedelta(0) < end - start <= timedelta(days=366):
        parser.error("Provide a nonempty UTC date window no longer than 366 days")
    try:
        report = summarize(read_snapshot(args.snapshot, start, end, args.model), start, end, args.model)
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
