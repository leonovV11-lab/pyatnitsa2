"""Check the additional historical series and reject revisions at the join.

The main snapshot never gets replaced by a later vendor response. Deribit
bars are indexed by UTC hour; ETF session date labels use 00:00 MSK. The
actual model applies its publication delays after this merge.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import UTC, datetime
from decimal import Decimal
from html.parser import HTMLParser
from io import BytesIO, StringIO
from itertools import pairwise
from pathlib import Path

import numpy as np

from research_crossspot_data import _read
from research_launch_context import DAY, FLOWS, INDEX, H, pinned
from research_launch_panel import safe_npz
from research_launch_study import table

OFR = "01e483568d1bf681ecd69c61b9c0dd42aa42e793c2a445c4a5a656c309b29a88"
FUNDS = {
    "bitcoin": [
        "IBIT",
        "FBTC",
        "BITB",
        "TBIT",
        "BTCO",
        "EZBC",
        "BRRR",
        "HODL",
        "BTCW",
        "MSBT",
        "GBTC",
        "BTC",
    ],
    "ethereum": [
        "ETHA",
        "ETHB",
        "FETH",
        "ETHW",
        "TETH",
        "ETHV",
        "QETH",
        "EZET",
        "MSSE",
        "ETHE",
        "ETH",
    ],
}
MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
PINS = {
    "BTC": "acaba73b6ef8a2d1984ee2d479dca624479debd1479c6663e974982a605dd687",
    "ETH": "58f3771bb71bba8d1802a6ef4ef64d3519f405a2a92fba76986b1feaa412ae35",
    "bitcoin": "a844051a11c6de08734ba500dd00eed9b5ed00436c81312a71eca50e0edcb797",
    "ethereum": "2fbe42033ef5321fadef01ac5bee9ff082e34c66a40ca60385a930cf0e5b438c",
}


def epoch(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


class Cells(HTMLParser):
    """Only read text in cells. No scripts, fetching, evaluation or links."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self.current = []
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.current = []
        if tag in ("td", "th"):
            self.current.append("")
            self.in_cell = True

    def handle_endtag(self, tag):
        if tag in ("td", "th", "tr"):
            self.in_cell = False
        if tag == "tr" and self.current:
            self.rows.append([v.strip() for v in self.current])

    def handle_data(self, data):
        if self.in_cell:
            self.current[-1] += data


def amount(text):
    if text == "-":
        return None
    negative = text.startswith("(") and text.endswith(")")
    token = text[1:-1] if negative else text
    if not re.fullmatch(
        r"(?:[0-9]{1,6}|[0-9]{1,3}(?:,[0-9]{3}){1,2})(?:\.[0-9])?", token
    ):
        raise ValueError("invalid fund flow")
    return Decimal(token.replace(",", "")) * (-1 if negative else 1)


def sessions(blob, columns):
    parser = Cells()
    parser.feed(blob.decode("utf8"))
    parser.close()
    header = False
    result = {}
    previous = 0
    for row in parser.rows:
        if row[-1] == "Total":
            if header or row[0] not in ("", "Date") or row[1:-1] != columns:
                raise ValueError("ambiguous fund header")
            header = True
            continue
        if not re.fullmatch(r"[0-9]{2} [A-Za-z]{3} 20[0-9]{2}", row[0]):
            if row[0][:1].isdigit():
                raise ValueError("invalid fund date")
            continue
        if not header or len(row) != len(columns) + 2:
            raise ValueError("wrong fund fields")
        day, mon, yr = row[0].split()
        label = (
            int(
                datetime(
                    int(yr), MONTHS.index(mon) + 1, int(day), tzinfo=UTC
                ).timestamp()
            )
            - 3 * H
        )
        if label <= previous:
            raise ValueError("duplicate or disordered fund flow")
        previous = label
        if not epoch("2026-11-01") - 3 * H <= label < epoch("2026-12-21") - 3 * H:
            continue
        parts = [x for s in row[1:-1] if (x := amount(s)) is not None]
        total = amount(row[-1])
        if not parts and total in (None, 0):
            continue
        if not parts or total is None or sum(parts) != total:
            raise ValueError("ETF provider total differs from the fund sum")
        result[label] = float(total)
    if not result:
        raise ValueError("empty daily flow report")
    return result


def decode_index(records, start, end):
    x = np.full((end - start) // H, np.nan)
    prev = -1
    for item in records:
        if len(item) != 5:
            raise ValueError("invalid volatility index")
        stamp, o, h, lo, c = item
        if (
            type(stamp) is not int
            or stamp % (H * 1000)
            or not start * 1000 <= stamp < end * 1000
            or stamp <= prev
            or not np.isfinite(item).all()
            or not 0 < lo <= min(o, c) <= max(o, c) <= h
        ):
            raise ValueError("bad index time or candle")
        x[(stamp // 1000 - start) // H] = c
        prev = stamp
    return x


def splice(t, x, dates, y, step):
    if (
        step <= 0
        or not len(t)
        or not len(dates)
        or t[0] > dates[0]
        or dates[0] > t[-1]
        or dates[-1] <= t[-1]
        or np.any(np.diff(t) != step)
        or np.any(np.diff(dates) != step)
        or len(x) != len(t)
        or len(y) != len(dates)
    ):
        raise ValueError("unexpected dates for join")
    k = int(np.searchsorted(t, dates[0]))
    n = len(t) - k
    if not np.array_equal(t[k:], dates[:n]) or not np.array_equal(
        x[k:], y[:n], equal_nan=True
    ):
        raise ValueError("overlap changed, retain earlier history")
    return np.r_[t, dates[n:]], np.concatenate((x, y[n:]))


def agreement(a, b):
    def read(path):
        rows = list(csv.reader(StringIO(_read(path, 500_000).decode("utf-8-sig"))))
        if not rows or len(rows) < 2 or any(len(r) != 2 for r in rows):
            raise ValueError("bad chart")
        return rows

    old, new = read(a), read(b)
    if old != new[: len(old)] or len(old) >= len(new):
        raise ValueError("history differs at the join")
    return len(old) - 1


def ofr(v):
    # Only late November/December decisions use this supplement. From
    # Nov 2 through the last required release New York is on UTC-5.
    blob = pinned(v / "macro_explore/ofr_snapshot.csv", OFR, 1_000_000)
    rows = list(csv.DictReader(StringIO(blob.decode("utf-8-sig"))))
    stamps = [epoch(row["Date"]) for row in rows]
    if not all(b > a for a, b in pairwise(stamps)):
        raise ValueError("OFR timestamp order")
    ready = []
    for i in range(5, len(rows) - 5):
        if stamps[i] < epoch("2026-11-02"):
            continue
        level = Decimal(rows[i]["OFR FSI"])
        ready.append(
            {
                "observation_date": rows[i]["Date"],
                "scenario_t5_ms": (stamps[i + 5] + 5 * H) * 1000,
                "ofr_fsi": level,
                "change_5_observations": level - Decimal(rows[i - 5]["OFR FSI"]),
            }
        )
    dest = v / "extra/macro_explore"
    dest.mkdir(exist_ok=True, parents=True)
    table(dest / "ofr_lag_scenarios.csv", ready)
    return len(ready)


def process(v: Path, m: Path):
    root = v / "extra/series"
    pins = json.loads(_read(root / "metadata.json", 8000))

    def data(k):
        if pins[k]["sha256"] != PINS[k]:
            raise ValueError("different December snapshot")
        return pinned(root / (k + ".bin"), PINS[k], 2_000_000)

    overlap = {}
    with np.load(BytesIO(pinned(m / "flows/data/funds.npz", FLOWS, 50_000))) as snap:
        old, initial = snap["days"], snap["x"]
    dates = np.arange(epoch("2026-11-01") - 3 * H, epoch("2026-12-21") - 3 * H, DAY)
    flows = np.full((len(dates), 2), np.nan)
    for j, (key, columns) in enumerate(FUNDS.items()):
        daily = sessions(data(key), columns)
        flows[:, j] = [daily.get(t, np.nan) for t in dates]
    days, x = splice(old, initial, dates, flows, DAY)
    overlap["fund_sessions_calendar"] = int((dates <= old[-1]).sum())
    safe_npz(root / "funds.npz", days=days, x=x)
    with np.load(BytesIO(pinned(m / "options/data/index.npz", INDEX, 500_000))) as snap:
        first, initial = int(snap["first"]), snap["x"]
    saved = first + np.arange(len(initial)) * H
    clock = np.arange(epoch("2026-11-25"), epoch("2026-12-21"), H)
    indexes = np.full((len(clock), 2), np.nan)
    for j, key in enumerate(("BTC", "ETH")):
        obj = json.loads(data(key))
        if obj["testnet"] is not False or obj["result"]["continuation"] is not None:
            raise ValueError("index page incomplete")
        indexes[:, j] = decode_index(
            obj["result"]["data"], int(clock[0]), int(clock[-1]) + H
        )
    _, x = splice(saved, initial, clock, indexes, H)
    overlap["index_hours"] = int((clock <= saved[-1]).sum())
    safe_npz(root / "index.npz", first=first, x=x)
    charts = sorted((v / "world").glob("*.csv"))
    if len(charts) != 10:
        raise ValueError("expected the original ten daily charts")
    overlap["fred_dates"] = sum(
        agreement(p, v / "extra/world" / p.name) for p in charts
    )
    overlap["ofr_extension_rows"] = ofr(v)
    return overlap


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("v", type=Path)
    cli.add_argument("m", type=Path)
    args = cli.parse_args()
    print(json.dumps(process(args.v, args.m), sort_keys=True))
