"""Verify the cash-settled daily growth constraint from two local OKX ZIPs.

The portfolio cannot earn more on its final day than the sum of its
sales proceeds. The opening mark of any assets carried into that day,
purchases, commissions, and losses are nonnegative deductions. Even
allowing the portfolio all recorded spot USDT turnover yields an upper
bound on those proceeds. Applies only to this tape, no deposits, no
borrowing, no external income and a terminal value settled in USDT.
No claim about arbitrary future markets or unfunded paper marks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_CEILING, Decimal, localcontext
from pathlib import Path
from zipfile import ZipFile

SHA = "a07c4334bd346f2de550fa06f4e286f892ea8080f266145ed75c4fb971746526"
HEADER = b"instrument_name,open,high,low,close,vol,vol_ccy,vol_quote,open_time,confirm"
FIRST = date(2025, 7, 1)
LAST = date(2026, 6, 30)
N_DAYS = (LAST - FIRST).days + 1
START = (
    int(datetime(2026, 6, 30, tzinfo=timezone(timedelta(hours=3))).timestamp()) * 1000
)
END = START + 86400000
MINUTE = 60000
AMOUNT = re.compile(rb"[0-9]{1,16}(?:\.[0-9]{1,25})?")
TARGET = Decimal("1.05")
DEFAULT = Path(__file__).with_name("launch_okx_ceiling.json")


class Counts:
    def __init__(self):
        self.assets: dict[bytes, bytearray] = {}
        self.minutes = set()
        self.active_assets: set[bytes] = set()
        self.amount = Decimal(0)
        self.rows = 0
        self.positive = 0

    def add(self, line: bytes):
        values = line.rstrip(b"\r\n").split(b",")
        if len(values) != 10:
            raise ValueError("invalid minute record")
        name = values[0]
        if not name.endswith(b"-USDT"):
            return
        t = int(values[8])
        if t % MINUTE:
            raise ValueError("unaligned timestamp")
        if t < START or t >= END:
            return
        if values[9] != b"1" or not AMOUNT.fullmatch(values[7]):
            raise ValueError("invalid or incomplete turnover")
        if name not in self.assets:
            self.assets[name] = bytearray(1440)
        slot = (t - START) // MINUTE
        if self.assets[name][slot]:
            raise ValueError("duplicate symbol minute")
        self.assets[name][slot] = 1
        self.minutes.add(t)
        quote = Decimal(values[7].decode("ascii"))
        self.rows += 1
        self.positive += int(quote > 0)
        if quote:
            self.active_assets.add(name)
        self.amount += quote

    def finish(self):
        if self.minutes != set(range(START, END, MINUTE)):
            raise ValueError("insufficient minute coverage")
        return {
            "assets": len(self.assets),
            "active_assets": len(self.active_assets),
            "partial_assets_minutes": {
                key.decode("ascii"): sum(x)
                for key, x in sorted(self.assets.items())
                if 0 in x
            },
            "minute_buckets": len(self.minutes),
            "symbol_minutes": self.rows,
            "positive_symbol_minutes": self.positive,
            "usdt_turnover": format(self.amount, "f"),
        }


def bound(turnover: Decimal, days: int = N_DAYS):
    if not turnover.is_finite() or turnover < 0 or not 1 <= days <= N_DAYS:
        raise ValueError("invalid amount or period")
    with localcontext() as ctx:
        ctx.prec = 1200
        initial = Decimal(1000)
        fixed = initial * (TARGET - 1)
        base = initial * TARGET ** (days - 1)
        needed = base * (TARGET - 1)
        # Compare before rounding. A pass is only a necessary condition.
        return {
            "initial_usdt": str(initial),
            "days": days,
            "daily_growth_factor": str(TARGET),
            "minimum_last_open": format(base, ".2f"),
            "minimum_last_gain": format(needed, ".2f"),
            "minimum_terminal": format(base + needed, ".2f"),
            "shortfall": format(max(Decimal(0), needed - turnover), ".2f"),
            "compounded_excluded": bool(needed > turnover),
            "flat_daily_target": str(fixed),
            "fixed_excluded": bool(fixed > turnover),
        }


MODEL_MIN = Decimal(10)
MODEL_SHARE = Decimal(".01")


def model_bound(turnover: Decimal):
    """One account, no inventory at inception and at most one holding per pair.

    Under the replay's spot terms the first purchase requires at least
    MODEL_MIN in cash. A sale consumes at most MODEL_SHARE of the bar's base
    quantity at VWAP or worse, hence the same share of gross quote turnover.
    Add the same one-sided cushion as in the V26 aggregate capacity check.
    Neither a starting amount below the minimum nor a shortfall on day 365
    permits daily compounding. No claim about a fixed daily amount.
    """
    if not turnover.is_finite() or turnover < 0:
        raise ValueError("invalid turnover")
    with localcontext() as ctx:
        ctx.prec = 1200
        growth = TARGET ** (N_DAYS - 1) * (TARGET - 1)
        sales = turnover * MODEL_SHARE * (1 + Decimal("1e-8")) + 10
        minimum_gain = MODEL_MIN * growth
        return {
            "max_share_per_bar": str(MODEL_SHARE),
            "minimum_purchase_usdt": str(MODEL_MIN),
            "sales_upper_with_cushion": str(
                sales.quantize(Decimal(".01"), rounding=ROUND_CEILING)
            ),
            "required_at_minimum": format(minimum_gain, ".2f"),
            "largest_possible_start_upper": str(
                (sales / growth).quantize(Decimal(".000001"), rounding=ROUND_CEILING)
            ),
            "all_positive_starts_excluded": bool(sales < minimum_gain),
        }


def certificate(folder: Path):
    raw = (folder / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("wrong archive manifest")
    catalog = json.loads(raw)["archives"]
    counts = Counts()
    sources = []
    with localcontext() as ctx:
        ctx.prec = 80
        for tag in [LAST.isoformat(), (LAST + timedelta(days=1)).isoformat()]:
            spec = catalog[tag]
            archive = folder / "zip" / (tag + ".zip")
            old = counts.amount
            rows = counts.rows
            with archive.open("rb") as stream:
                if (
                    archive.stat().st_size != spec["bytes"]
                    or hashlib.file_digest(stream, "sha256").hexdigest()
                    != spec["sha256"]
                ):
                    raise ValueError("wrong ZIP")
                stream.seek(0)
                with ZipFile(stream) as z:
                    if (
                        z.namelist() != [spec["member"]]
                        or z.infolist()[0].file_size != spec["member_bytes"]
                    ):
                        raise ValueError("wrong archive content")
                    h = hashlib.sha256()
                    with z.open(spec["member"]) as f:
                        head = f.readline()
                        if head.rstrip(b"\r\n") != HEADER:
                            raise ValueError("wrong header")
                        h.update(head)
                        for line in f:
                            h.update(line)
                            counts.add(line)
                    if h.hexdigest() != spec["member_sha256"]:
                        raise ValueError("wrong CSV")
            sources.append(
                {
                    "utc8_date": tag,
                    "url": spec["url"],
                    "zip_sha256": spec["sha256"],
                    "csv_sha256": h.hexdigest(),
                    "symbol_minutes": counts.rows - rows,
                    "usdt_turnover": format(counts.amount - old, "f"),
                }
            )
        return {
            "manifest_sha256": SHA,
            "first_msk": str(FIRST),
            "last_msk": str(LAST),
            "last_day_ms_half_open": [START, END],
            "sources": sources,
            "recorded": counts.finish(),
            "cash_settlement": bound(counts.amount),
            "model_terms": model_bound(counts.amount),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archives", type=Path, help="V26 directory containing manifest.json and zip/"
    )
    parser.add_argument(
        "--emit", action="store_true", help="Print an independently recomputed record"
    )
    args = parser.parse_args()
    if args.emit and not args.archives:
        parser.error("--emit needs --archives")
    raw = certificate(args.archives) if args.archives else None
    if args.emit:
        print(json.dumps(raw, sort_keys=True, indent=2))
        return
    result = json.loads(DEFAULT.read_bytes())
    if raw is not None and raw != result:
        raise ValueError("record differs from independently read minutes")
    q = Decimal(result["recorded"]["usdt_turnover"])
    if (
        result["manifest_sha256"] != SHA
        or result["first_msk"] != str(FIRST)
        or result["last_msk"] != str(LAST)
        or result["last_day_ms_half_open"] != [START, END]
        or result["recorded"]["minute_buckets"] != 1440
        or sum(Decimal(x["usdt_turnover"]) for x in result["sources"]) != q
        or sum(x["symbol_minutes"] for x in result["sources"])
        != result["recorded"]["symbol_minutes"]
        or result["cash_settlement"] != bound(q)
        or result["model_terms"] != model_bound(q)
    ):
        raise ValueError("record fails arithmetic or date checks")
    print(
        "ZIP, minute and arithmetic checks"
        if raw is not None
        else "Arithmetic check only"
    )
    print(json.dumps(result["cash_settlement"], sort_keys=True))
    print(json.dumps(result["model_terms"], sort_keys=True))


if __name__ == "__main__":
    main()
