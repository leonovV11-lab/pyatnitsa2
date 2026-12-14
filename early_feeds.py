"""Bounded, public-only observations for the OKX spot research monitor."""

import asyncio
import json
import math
import re
import time
from dataclasses import dataclass

import aiohttp

OKX = "https://www.okx.com/api/v5/"
SPOT = "https://data-api.binance.vision/api/v3/ticker/bookTicker"
INTEREST = "https://fapi.binance.com/futures/data/openInterestHist"


@dataclass(frozen=True, slots=True)
class Context:
    symbol: str
    observed_at: float
    imbalance: float | None = None
    buy_share: float | None = None
    oi_change: float | None = None
    liquidations_usdt: float | None = None
    lead: float | None = None
    bid: float | None = None
    ask: float | None = None


def _positive(value) -> float:
    n = float(value)
    if not 0 < n < math.inf or isinstance(value, bool):
        raise ValueError("Invalid public market value")
    return n


async def _get(session, url, **params):
    try:
        async with session.get(url, params=params, allow_redirects=False,
                               timeout=aiohttp.ClientTimeout(total=3.5)) as r:
            if r.status != 200:
                return None
            payload = bytearray()
            async for chunk in r.content.iter_chunked(16384):
                payload.extend(chunk)
                if len(payload) > 256_000:
                    return None
            item = json.loads(payload)
            if url.startswith(OKX):
                return item["data"] if item["code"] == "0" else None
            return item
    except (aiohttp.ClientError, TimeoutError, TypeError, ValueError, KeyError, OSError):
        return None


def _book(rows, now):
    book = rows[0]
    observed_at = _positive(book["ts"]) / 1000
    if not 0 <= now - observed_at <= 5:
        return None, None, None, None
    bids, asks = [[(_positive(p), _positive(q)) for p, q, *_ in book[key]] for key in ("bids", "asks")]
    bid, ask = bids[0][0], asks[0][0]
    if bid > ask or (ask - bid) / ask > 0.003:
        return None, None, None, None
    if max(p for p, _ in bids) != bid or min(p for p, _ in asks) != ask:
        return None, None, None, None
    buy = _positive(sum(p * q for p, q in bids if p >= bid * 0.998))
    sell = _positive(sum(p * q for p, q in asks if p <= ask * 1.002))
    return (buy - sell) / _positive(buy + sell), bid, ask, observed_at


def _flow(rows, inst, now):
    trades = {}
    latest = 0.0
    for row in rows:
        stamp = _positive(row["ts"]) / 1000
        if row["instId"] != inst or not 0 <= now - stamp <= 60:
            continue
        key = row["tradeId"]
        if not key or key in trades or row["side"] not in ("buy", "sell"):
            return None
        latest = max(latest, stamp)
        trades[key] = row["side"], _positive(row["px"]) * _positive(row["sz"])
    if len(trades) < 5 or now - latest > 10:
        return None
    return sum(v for side, v in trades.values() if side == "buy") / _positive(sum(v for _, v in trades.values()))


def _oi(rows, symbol, now):
    t = int(now // 300) * 300 - 300
    records = {}
    for r in rows:
        ts = _positive(r["timestamp"]) / 1000
        if r["symbol"] != symbol or ts in records:
            return None
        records[ts] = _positive(r["sumOpenInterest"])
    return _positive(records[t] / records[t - 300]) - 1


def _liquidations(rows, rules, inst, now):
    contract = rules[0]
    swap = inst + "-SWAP"
    if (contract["instId"] != swap or contract["ctValCcy"] != inst.split("-")[0]
            or contract["ctType"] != "linear"):
        return None
    amount = _positive(contract["ctVal"]) * _positive(contract["ctMult"])
    # Published bankruptcy prices give approximate size, not execution prices or a complete tape.
    trades = [_positive(x["sz"]) * amount * _positive(x["bkPx"]) for group in rows
              if group["instId"] == swap for x in group["details"]
              if 0 <= now - _positive(x["ts"]) / 1000 <= 900]
    return _positive(sum(trades)) if trades else None


def _safe(func, *values):
    try:
        return func(*values)
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return None


def _lead(row, code, ask):
    if row["symbol"] != code or _positive(row["bidPrice"]) > _positive(row["askPrice"]):
        return None
    if not (_positive(row["bidQty"]) and _positive(row["askQty"])):
        return None
    change = _positive(_positive(row["bidPrice"]) / ask) - 1
    return change if abs(change) <= 0.03 else None


async def collect_context(session, symbol: str) -> Context:
    if not re.fullmatch(r"[A-Z0-9]{1,16}/USDT", symbol):
        raise ValueError("Expected an OKX spot pair quoted in USDT")
    code, inst = symbol.replace("/", ""), symbol.replace("/", "-")
    start = time.time()
    book, flow, interest, liquidations, rules, quote = await asyncio.gather(
        _get(session, OKX + "market/books", instId=inst, sz=20),
        _get(session, OKX + "market/trades", instId=inst, limit=100),
        _get(session, INTEREST, symbol=code, period="5m", limit=4),
        _get(session, OKX + "public/liquidation-orders", instType="SWAP", uly=inst, state="filled", limit=100),
        _get(session, OKX + "public/instruments", instType="SWAP", instId=inst + "-SWAP"),
        _get(session, SPOT, symbol=code),
    )
    now = time.time()
    if not 0 <= now - start <= 5:
        return Context(symbol, start)
    imbalance, bid, ask, book_time = _safe(_book, book, now) or (None, None, None, None)
    # Use the exchange timestamp, not the time we started the request.
    return Context(symbol, book_time if book_time is not None else start, imbalance, _safe(_flow, flow, inst, now), _safe(_oi, interest, code, now),
                   _safe(_liquidations, liquidations, rules, inst, now),
                   _safe(_lead, quote, code, ask) if ask else None, bid, ask)
