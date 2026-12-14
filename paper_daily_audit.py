"""Audit a paper-only equity series. Never calls an exchange or writes account data."""

import argparse
import csv
import json
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median


def load_equity(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["date", "equity"]:
            raise ValueError("CSV header must be date,equity")
        rows = []
        for n, row in enumerate(reader, 2):
            try:
                if set(row) != {"date", "equity"}:
                    raise ValueError
                day = date.fromisoformat(row["date"])
                equity = Decimal(row["equity"])
                if row["date"] != day.isoformat() or not equity.is_finite() or equity <= 0:
                    raise ValueError
                if rows and (day - rows[-1][0]).days != 1:
                    raise ValueError("missing, duplicate or out-of-order UTC day")
            except (TypeError, ValueError, InvalidOperation) as exc:
                raise ValueError(f"CSV line {n}: invalid date/equity or nonconsecutive UTC day") from exc
            rows.append((day, equity))
        if len(rows) < 2:
            raise ValueError("At least two daily equity snapshots are required")
        return rows


def audit(rows, target_pct):
    pct = Decimal(100)
    changes = [pct * (end / start - 1) for (_, start), (_, end) in zip(rows, rows[1:])]
    peak = rows[0][1]
    drawdown = Decimal(0)
    for _, equity in rows:
        peak = max(peak, equity)
        drawdown = max(drawdown, pct * (1 - equity / peak))

    def rounded(value):
        return str(round(value, 6))

    return {
        "from_utc": rows[0][0].isoformat(),
        "to_utc": rows[-1][0].isoformat(),
        "complete_intervals": len(changes),
        "target_pct": str(target_pct),
        "target_hit_days": sum(change >= target_pct for change in changes),
        "losing_days": sum(change < 0 for change in changes),
        "net_return_pct": rounded(pct * (rows[-1][1] / rows[0][1] - 1)),
        "median_day_pct": rounded(median(changes)),
        "worst_day_pct": rounded(min(changes)),
        "max_drawdown_daily_close_pct": rounded(drawdown),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+", help="Paper equity CSV(s) over identical UTC dates")
    parser.add_argument("--target-pct", type=Decimal, default=Decimal(10))
    args = parser.parse_args()
    try:
        if not args.target_pct.is_finite() or args.target_pct <= 0:
            raise ValueError("target must be finite and positive")
        series = [load_equity(path) for path in args.csv]
        reference = series[0]
        if any(rows[0] != reference[0] or rows[-1][0] != reference[-1][0]
               for rows in series[1:]):
            raise ValueError("Comparisons need identical UTC dates and starting equity")
        result = [{"file": str(path), **audit(rows, args.target_pct)}
                  for path, rows in zip(args.csv, series)]
    except (OSError, ValueError, ArithmeticError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps({"mode": "paper_only", "reports": result}, indent=2))


if __name__ == "__main__":
    main()
