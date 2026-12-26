"""Offline replay of independent spot-entry checks, one saved setup per UTF-8 JSON line.

Run in a dedicated process with the project dependencies, e.g. in PowerShell:
    Get-Content archive.jsonl -Encoding UTF8 | python research_handler_replay.py --latency-ms 1000

Rows are chronological by decision_at. All timestamps are UTC Unix seconds.
Each row scopes one venue and one setup.symbol. Required fields:
  * venue (okx/binance), kind (news/chart), setup_at, decision_at, entry_headroom (bool)
  * setup as passed to refresh_technical_setup, including snapshot_5m_close, symbol,
    strategy, score, reference, atr, stop, tp1, tp2 and applicable confirmation fields
  * for news, news.{published_at,available_at} and setup.event_known_at matching
    available_at (first usable receipt of that revision, not its publication)
  * fee_rate as a fraction, hypothetical spendable and risk in quote currency
  * rules.{available_at,tick_size,quantity_step,min_quantity} plus applicable
    max_quantity, min_price, max_price, min_notional and max_notional
  * books, full snapshots with observed_at (request start), available_at (receipt),
    optional source_at (exchange time), bids and asks as ordered [price, base_size]
    pairs, best first, up to 20 per side. Use decimal strings for prices and sizes.

See tests/test_handler_replay.py for a complete synthetic example. Omit identifiers,
messages, keys and account data. Only the pricing, minimum-size and guarded sizing
stages are replayed. Candidate discovery, news verification, account state, delivery
and exits are outside this archive. The delayed model consumes visible asks once
at the frozen buy limit. It cannot infer actual fills, queue position, hidden depth,
shared liquidity, execution between samples or P&L. Never aggregate as a portfolio.
"""

import argparse
import json
import sys
from collections.abc import Iterable
from contextlib import closing
from decimal import Decimal, localcontext
from types import SimpleNamespace
from unittest.mock import patch

import live_market_check
import market
from continuation_strategy import MINUTE_CONFIRMED_CONTINUATION
from live_checked_plan import checked_plan
from market import (
    DEFAULT_QUOTE_MAX_AGE,
    InstrumentRules,
    MarketError,
    OrderBook,
    Quote,
    _book_levels,
    _decimal,
)


class _Missing(ValueError):
    """A snapshot or necessary field was unavailable at the cutoff."""


def _time(value) -> float:
    if type(value) not in (float, int) or not 0 < value < 253402300800:
        raise ValueError("Expected UTC seconds")
    return float(value)


def _required(row, key):
    if row.get(key) is None:
        raise _Missing(f"missing_{key}")
    return row[key]


def _check_identity(raw: dict, venue: str, symbol: str):
    if raw.get("venue", venue) != venue or raw.get("symbol", symbol) != symbol:
        raise ValueError("Market mismatch")


class _RecordedMarket:
    """Only the archived instrument rules are callable. No transport is constructed."""

    def __init__(self, venue, symbol, raw, now):
        self.exchange = venue
        identity = market.spot_identity(venue, symbol)
        _check_identity(raw, venue, symbol)
        if _time(raw["available_at"]) > now:
            raise _Missing("rules_unavailable")
        bounds = {k: _decimal(raw[k]) if raw.get(k) is not None else None for k in
                  ("max_quantity", "min_price", "max_price", "min_notional", "max_notional")}
        self.rules = InstrumentRules(
            venue, symbol, identity.native_id, identity.base, identity.quote,
            _decimal(raw["tick_size"]), _decimal(raw["quantity_step"]), _decimal(raw["min_quantity"]), **bounds,
        )

    async def instrument_rules(self, symbol):
        if symbol != self.rules.symbol:
            raise MarketError("Market mismatch")
        return self.rules


def _book_at(books, rules, cutoff, *, after=None) -> tuple[OrderBook, float]:
    # Receipt controls availability. The earlier request/source time controls freshness.
    if not isinstance(books, list):
        raise TypeError("Expected an array of snapshots")
    latest = None
    for raw in books:
        received = _time(raw["available_at"])
        if received <= cutoff and (latest is None or received >= latest["available_at"]):
            latest = raw
    if latest is None:
        raise _Missing("book_unavailable")
    _check_identity(latest, rules.venue, rules.symbol)
    observed = _time(latest["observed_at"])
    source = _time(latest["source_at"]) if latest.get("source_at") is not None else None
    if max(observed, source or observed) > latest["available_at"]:
        raise ValueError("Impossible book timestamp")
    stamp = min(observed, source or observed)
    if after is not None and stamp <= after:
        raise _Missing("no_post_decision_book")
    if cutoff - stamp > DEFAULT_QUOTE_MAX_AGE:
        raise _Missing("stale_book")
    if not latest.get("bids") or not latest.get("asks"):
        raise _Missing("incomplete_depth")
    bids = _book_levels(latest["bids"], bids=True)
    asks = _book_levels(latest["asks"], bids=False)
    if bids[0][0] > asks[0][0]:
        raise ValueError("Crossed book")
    return OrderBook(rules.symbol, rules.venue, bids, asks, stamp, source), latest["available_at"]


def _setup(row, now):
    setup = _required(row, "setup").copy()
    ready, closed = _time(row["setup_at"]), _time(setup["snapshot_5m_close"])
    if ready > now:
        raise _Missing("setup_unavailable")
    if closed > ready:
        raise ValueError("Unclosed candle")
    if row["kind"] != "news" and (row["kind"] != "chart" or "event_known_at" in setup or "news" in row):
        raise ValueError("Ambiguous setup source")
    for field in ("reference", "atr", "stop", "tp1", "tp2"):
        setup[field] = float(_decimal(setup[field]))
    if not setup["stop"] < setup["reference"] < setup["tp1"] <= setup["tp2"]:
        raise ValueError("Invalid setup levels")
    if setup["strategy"] == MINUTE_CONFIRMED_CONTINUATION:
        _decimal(setup["confirmation_level"])
        _time(setup["confirmed_at"])
    if "confirmed_at" in setup and _time(setup["confirmed_at"]) > ready:
        raise _Missing("confirmation_unavailable")
    if not isinstance(row["entry_headroom"], bool):
        raise TypeError("Expected a boolean")
    return setup


def _check_news(row, setup):
    news = _required(row, "news")
    known = _time(news["available_at"])
    if known > row["setup_at"]:
        raise _Missing("news_unavailable")
    if (_time(news["published_at"]) > known or _time(setup["event_known_at"]) != known
            or known + live_market_check.FIVE_MINUTES > setup["snapshot_5m_close"]):
        raise ValueError("No complete post-news candle")


async def _one(row, now, delay, index):
    arrival = now + delay
    out = {"row": index, "decision_at": now, "arrival_at": arrival, "mode": "snapshot_model",
           "stage": "setup"}
    try:
        setup = _setup(row, now)
        out["setup_at"] = row["setup_at"]
        if setup.get("eligible", True) is not True:
            return dict(out, status="rejected", reason="ineligible_setup")
        if row["kind"] == "news":
            out["stage"] = "news"
            _check_news(row, setup)
            out["news_available_at"] = setup["event_known_at"]
        out["stage"] = "rules"
        symbol = setup["symbol"]
        venue = _RecordedMarket(row["venue"], symbol, _required(row, "rules"), now)
        _check_identity(setup, venue.exchange, symbol)
        out.update(venue=venue.exchange, symbol=symbol)
        fee = float(_decimal(row["fee_rate"], allow_zero=True))
        spendable, risk = _decimal(row["spendable"], allow_zero=True), _decimal(row["risk"])
        out["stage"] = "decision"
        depth, received = _book_at(_required(row, "books"), venue.rules, now)
        bid, bid_size = depth.bids[0]
        ask, ask_size = depth.asks[0]
        quote = Quote(symbol, venue.exchange, float(bid), float(ask), float(bid_size),
                      float(ask_size), depth.observed_at, depth.source_at)
        out.update(bid=str(bid), ask=str(ask), book_at=depth.observed_at,
                   book_available_at=received, book_time_quality=depth.time_quality)
        # Rebind only the two modules' clock references in this standalone process.
        # The recorded market coroutine performs no I/O or suspension.
        clock = SimpleNamespace(time=lambda: now)
        with patch.object(market, "time", clock), patch.object(live_market_check, "time", clock):
            plan, reason = await live_market_check.refresh_technical_setup(
                venue, setup, fee, quote=quote, allow_entry_headroom=row["entry_headroom"],
            )
            if plan is None:
                return dict(out, status="rejected", reason=reason)
            reason = await live_market_check.minimum_order_block_reason(
                venue, symbol, plan, None, available_quote=spendable,
                quote=quote if setup["strategy"] == MINUTE_CONFIRMED_CONTINUATION else None,
            )
            if reason:
                return dict(out, status="rejected", reason=reason)
            try:
                model = checked_plan(venue.rules, depth, plan, spendable=spendable, risk=risk)
            except MarketError as exc:
                return dict(out, status="rejected", reason=str(exc))

        out.update(stage="arrival", limit=str(model.price), requested=str(model.quantity),
                   valid_until=plan["valid_until"])
        if arrival >= plan["valid_until"]:
            return dict(out, status="expired")
        arrival_book, arrival_received = (
            _book_at(row["books"], venue.rules, arrival, after=now) if delay else (depth, received)
        )
        out.update(arrival_book_at=arrival_book.observed_at, arrival_book_available_at=arrival_received,
                   arrival_book_time_quality=arrival_book.time_quality, arrival_bid=str(arrival_book.bids[0][0]),
                   arrival_ask=str(arrival_book.asks[0][0]))
        with localcontext() as ctx:
            ctx.prec = 80
            supply = sum((size for price, size in arrival_book.asks if price <= model.price), Decimal(0))
            filled = min(model.quantity, supply)
            if not filled:
                return dict(out, status="unfilled", filled="0")
            with patch.object(market, "time", SimpleNamespace(time=lambda: arrival)):
                fill = arrival_book.execution(filled, side="buy")
            return dict(out, status="full" if filled == model.quantity else "partial",
                        filled=str(filled), average_price=str(fill.average_price))
    except _Missing as exc:
        return dict(out, status="missing_data", reason=str(exc))
    except KeyError:
        return dict(out, status="missing_data", reason="missing_field")
    except (ValueError, TypeError, ArithmeticError, MarketError, AttributeError):
        return dict(out, status="invalid_data", reason="invalid_archive_input")


def _immediate(coroutine):
    """Drive a non-suspending handler once. Even an idle asyncio loop opens sockets on Windows."""
    with closing(coroutine):
        try:
            coroutine.send(None)
        except StopIteration as done:
            return done.value
        raise RuntimeError("Offline handler suspended. Replay requires immediate archived inputs.")


def replay(rows: Iterable[dict], *, latency_ms: int) -> list[dict]:
    """Replay independent decisions in archive order without sorting away chronology errors."""
    if type(latency_ms) is not int or not 0 <= latency_ms < 2**53:
        raise ValueError("latency_ms must be a nonnegative integer")
    results = []
    previous = 0
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise TypeError(f"Invalid row {index}")
        now = _time(row.get("decision_at"))
        if now < previous:
            raise ValueError(f"Out-of-order decision at row {index}")
        results.append(_immediate(_one(row, now, latency_ms / 1000, index)))
        previous = now
    if not results:
        raise ValueError("Empty archive")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--latency-ms", type=int, required=True)
    args = parser.parse_args()
    try:
        rows = (json.loads(line) for line in sys.stdin.buffer if line.strip())
        results = replay(rows, latency_ms=args.latency_ms)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    for result in results:
        print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
