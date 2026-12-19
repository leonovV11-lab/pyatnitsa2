"""One-off public data capture and replay. No account data, signals, scheduling or orders."""
import argparse
import json
import sys
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from research_spot_challenge import btc_flows, btc_orders
from research_spot_portfolio import (
    BUDGET,
    CASES,
    DAY,
    FILL_DELAY,
    MSK,
    Tape,
    Terms,
    midnight,
    simulate,
)
from research_spot_signals import HISTORY, RULES
from research_spot_sources import FLOW, validate_daily
from weekly_goal import WEEKLY_CONTINUATION_PERCENT, WEEKLY_PROFIT_TARGET

PUBLIC = "https://data-api.binance.vision/api/v3/"
VERSION = "btc-quote-84-v1"


def public_resource(name: str, **params):
    if name not in ("klines", "exchangeInfo", "time"):
        raise ValueError("Unsupported public resource")
    url = PUBLIC+name+("?"+urlencode(params) if params else "")
    for attempt in range(4):
        time.sleep(.25)
        try:
            request = Request(url, headers={"User-Agent": "SpotStudy/1.0"})
            with urlopen(request, timeout=16) as response:
                return json.load(response)
        except (URLError, TimeoutError) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and 400 <= exc.code < 500):
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Unavailable public data")


def closes(symbol: str, first: int, end: int, morning: bool = False) -> list:
    lag = FILL_DELAY if morning else 0
    rows = []
    for a in range(first+lag, end+lag, DAY*1000):
        b = min(a+DAY*1000, end+lag)
        history = public_resource("klines", symbol=symbol, interval="1d", startTime=a*1000,
                                  endTime=b*1000-1, limit=1000, timeZone="-06:00" if morning else "03:00")
        for r in history:
            t, rem = divmod(r[0], 1000)
            if rem or not a <= t < b or (t-a) % DAY:
                raise ValueError("Unexpected candle clock")
            if morning:
                # The last shifted day can be incomplete. Never use its close or volume as a signal.
                if r[8] > 0:
                    rows.append([t, float(r[1])])
            elif r[6]+1 == r[0]+DAY*1000 and r[8] > 0:
                rows.append([t, *(float(r[k]) for k in (1, 2, 3, 4, 5, 7, 10))])
    return rows


def capture(first: int, end: int) -> dict:
    server = int(public_resource("time")["serverTime"])//1000
    if (server < end or first >= end or (end+10800) % DAY or
            (first+10800) % DAY or datetime.fromtimestamp(first, MSK).weekday()):
        raise ValueError("Start on Monday MSK, stop after the last completed day")
    info = public_resource("exchangeInfo", symbols=json.dumps(list(FLOW), separators=(",", ":")))
    rules = {}
    for symbol in info["symbols"]:
        filters = {x["filterType"]: x for x in symbol["filters"]}
        lot = filters["LOT_SIZE"]
        cap = float(filters.get("MARKET_LOT_SIZE", lot)["maxQty"])
        maximum = float(lot["maxQty"])
        rules[symbol["symbol"]] = [float(filters["PRICE_FILTER"]["tickSize"]), float(lot["stepSize"]),
                                   float(lot["minQty"]), min(cap or maximum, maximum),
                                   float(filters["NOTIONAL"]["minNotional"])]
    data = {}
    start = first-HISTORY*DAY
    for s in FLOW:
        q = s[:-4]+"BTC"
        data[s] = {"daily": closes(s, start, end), "morning": closes(s, first, end, True),
                   "btc": closes(q, first-31*DAY, end) if s != "BTCUSDT" else []}
    return {"model": VERSION, "fetched": server, "first": first, "end": end, "rules": rules, "series": data}


def dataset(snapshot: dict) -> tuple[Tape, np.ndarray]:
    first, end = snapshot["first"], snapshot["end"]
    start = first-HISTORY*DAY
    if (snapshot["model"] != VERSION or snapshot["fetched"] < end or (end+10800) % DAY
            or not first < end or set(snapshot["series"]) != set(FLOW)
            or set(snapshot["rules"]) != set(FLOW)):
        raise ValueError("Unsupported or incomplete snapshot")
    fields = np.full((8, (end-start)//DAY, len(FLOW)), np.nan)
    terms = []
    raw = {}
    for j, s in enumerate(FLOW):
        terms.append(Terms(*[Decimal(str(z)) for z in snapshot["rules"][s]]))
        daily = np.array(snapshot["series"][s]["daily"], dtype=float)
        morning = np.array(snapshot["series"][s]["morning"], dtype=float)
        if (daily.shape != (fields.shape[1], 8) or not np.array_equal(daily[:, 0], np.arange(start, end, DAY))
                or morning.shape != ((end-first)//DAY, 2) or not np.isfinite(morning).all()
                or not np.array_equal(morning[:, 0], np.arange(first, end, DAY)+FILL_DELAY)):
            raise ValueError(f"{s}: missing or duplicate execution days")
        fill = np.full(len(daily), np.nan)
        fill[HISTORY:] = morning[:, 1]
        validate_daily(np.column_stack((daily, fill)), start, end)
        fields[:7, :, j] = daily[:, 1:].T
        fields[7, :, j] = fill
        if s != "BTCUSDT":
            quote = np.array(snapshot["series"][s]["btc"], dtype=float).reshape(-1, 8)
            if len(quote):
                validate_daily(np.column_stack((quote, np.full(len(quote), np.nan))), start, end)
            raw[s[:-4]+"BTC"] = quote[:, [0, 6, 7]]
    tape = Tape(start, FLOW, tuple(terms), fields)
    return tape, btc_flows(tape, raw)


def weekly_review(ledger: dict) -> dict:
    """Assess *every* complete week on starting NAV. A short tail never earns a pass."""
    weeks, daily = ledger["weeks"], ledger["daily"]
    if not weeks or not daily or len(weeks) != (len(daily)+6)//7:
        raise ValueError("Missing daily or weekly records")
    first = weeks[0]["start"]
    if (first+10800) % DAY or datetime.fromtimestamp(first, MSK).weekday():
        raise ValueError("Weeks must begin on Moscow Monday")
    for i, row in enumerate(weeks):
        length = min(len(daily)-i*7, 7)
        if row["start"] != first+i*7*DAY or row.get("partial_days") != (length if length < 7 else None):
            raise ValueError("Week or tail out of order")
        previous = daily[i*7-1] if i else float(BUDGET)
        if (row["start_nav"] != previous or row["end_nav"] != daily[i*7+length-1]
                or not 0 < previous < float("inf") or not 0 < row["end_nav"] < float("inf")):
            raise ValueError("Portfolio balance is discontinuous")
        required = Decimal(str(previous)) * (1 + WEEKLY_PROFIT_TARGET)
        expected_hit = length == 7 and Decimal(str(row["end_nav"])) >= required
        if (not np.isfinite(row["pct"]) or abs(row["pct"]-100*(row["end_nav"]/previous-1)) > 1e-8
                or row["hit"] != expected_hit):
            raise ValueError("Return or target is inconsistent with equity")
    full = weeks[:len(daily)//7]
    missed = [w for w in full if not w["hit"]]
    longest = current = 0
    for row in full:
        current = current+1 if row["hit"] else 0
        longest = max(longest, current)
    return {
        "target_pct": WEEKLY_CONTINUATION_PERCENT,
        "complete_weeks": len(full), "hits": len(full)-len(missed), "missed": len(missed),
        "met_every_week": bool(full) and not missed, "longest_hit_streak": longest,
        "first_missed_week": missed[0]["start"] if missed else None,
        "positive_weeks": sum(w["pct"] > 0 for w in full),
        "idle_weeks": sum(w["exposed"] == 0 for w in full),
        "worst_week_pct": min((w["pct"] for w in full), default=None),
        "best_week_pct": max((w["pct"] for w in full), default=None),
        "completed_return_pct": 100*(full[-1]["end_nav"]/float(BUDGET)-1) if full else None,
        "partial_days": len(daily) % 7, "model_entries": len(ledger["trades"]),
        "estimated_return_pct": 100*(daily[-1]/float(BUDGET)-1), "drawdown_pct": ledger["drawdown"],
    }


def evaluate(snapshot: dict) -> dict:
    tape, quotes = dataset(snapshot)
    first, end = snapshot["first"], snapshot["end"]
    strategy, control, available = btc_orders(tape, quotes, first, end)
    if available == 0:
        raise ValueError("No liquid BTC-quoted histories for the specified interval")
    result = {"model": VERSION, "first": first, "end_exclusive": end,
              "budget": float(BUDGET), "average_pairs_with_data": available, "tests": {}}
    for model, plan in (("btc_flow", strategy), ("usdt_control", control)):
        tests = {}
        for case in ("base", "stress"):
            item = simulate(tape, first, end, RULES["same_clock_scale"], plan, CASES[case], allow_partial=True)
            tests[case] = {"summary": weekly_review(item), "ledger": item}
        result["tests"][model] = tests
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--capture", action="store_true", help="Read public Binance candles and create a new local file")
    parser.add_argument("--start", help="Monday in Moscow, YYYY-MM-DD")
    parser.add_argument("--end", help="Exclusive Moscow date, defaults to today")
    args = parser.parse_args()
    if args.capture:
        if not args.start or args.snapshot.exists():
            parser.error("--capture needs --start and a new filename")
        end = args.end or datetime.now(MSK).date().isoformat()
        raw = capture(midnight(args.start), midnight(end))
        result = evaluate(raw)
        with args.snapshot.open("x", encoding="utf-8") as file:
            json.dump(raw, file, allow_nan=False, sort_keys=True, separators=(",", ":"))
    else:
        if args.start or args.end:
            parser.error("Replay uses the dates stored in the snapshot")
        result = evaluate(json.loads(args.snapshot.read_bytes()))
    json.dump(result, sys.stdout, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()
