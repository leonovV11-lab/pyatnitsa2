"""Read public spot data through the installed CCXT exchange registry."""

import asyncio
import re
import time
from collections.abc import Mapping
from decimal import Decimal
from importlib import import_module
from itertools import pairwise
from typing import Any

import pandas as pd

from market import (
    _CATALOG_RETRY_SECONDS,
    _CATALOG_TTL,
    _DEPTH_LEVELS,
    _INTERVALS,
    _MAX_CATALOG_ROWS,
    DEFAULT_QUOTE_MAX_AGE,
    CandleClose,
    InstrumentRules,
    Market,
    MarketCapabilities,
    MarketError,
    OrderBook,
    Quote,
    SpotIdentity,
    _book_levels,
    _decimal,
    _number,
    _optional_bound,
    historical_minute_close,
    valid_asset_code,
)

_EXCHANGE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
_ALIASES = {
    "coinbase advanced": "coinbase",
    "gate.io": "gate",
    "gateio": "gate",
    "kraken pro": "kraken",
    "байбит": "bybit",
    "битгет": "bitget",
    "кракен": "kraken",
    "кукоин": "kucoin",
    "коинбейс": "coinbase",
}
_BOOK_FALLBACK_LIMIT = 8
_BATCH_LIMIT = 64


class BatchQuotesUnavailable(MarketError):
    """This connector has no native market-wide spot quote endpoint."""


def _library() -> Any:
    try:
        return import_module("ccxt.async_support")
    except ImportError:
        raise MarketError("The public CCXT connector is unavailable") from None


def resolve_ccxt_exchange(text: str) -> str | None:
    """Resolve a typed exchange ID or a common alias without accepting a URL."""
    typed = text.strip().casefold()
    exchange = _ALIASES.get(typed, re.sub(r"[ .]+", "", typed))
    if not _EXCHANGE_ID.fullmatch(exchange):
        return None
    try:
        return exchange if exchange in _library().exchanges else None
    except MarketError:
        return None


def _mapping(value: object) -> Mapping:
    if not isinstance(value, Mapping):
        raise MarketError("Invalid public market response")
    return value


def _stamp(value: object, started: float) -> tuple[float, float | None]:
    try:
        source = None if value is None else _number(value) / 1000
    except (TypeError, ValueError, OverflowError):
        raise MarketError("Invalid order book timestamp") from None
    now = time.time()
    if source is not None and not 0 < source <= now:
        raise MarketError("Invalid order book timestamp")
    observed = min(source, started) if source is not None else started
    if not 0 <= now - observed <= DEFAULT_QUOTE_MAX_AGE:
        raise MarketError("Stale public order book")
    return observed, source


def _candle(raw: object, interval: int, cutoff: int):
    if not isinstance(raw, (list, tuple)) or len(raw) != 6:
        return None
    stamp = raw[0]
    if type(stamp) is not int or stamp <= 0 or stamp % interval or stamp + interval > cutoff:
        return None
    try:
        op, hi, lo, cl, volume = map(_number, raw[1:])
    except (TypeError, ValueError, OverflowError):
        return None
    if 0 < lo <= min(op, cl) <= max(op, cl) <= hi and volume >= 0:
        return stamp, op, hi, lo, cl, volume
    return None


class CcxtMarket(Market):
    """Expose the same public interface as a native Market for a CCXT spot venue."""

    def __init__(self, exchange: str, *, all_spot: bool = True):
        ccxt = _library()
        if not _EXCHANGE_ID.fullmatch(exchange) or exchange not in ccxt.exchanges:
            raise MarketError("Exchange is absent from the installed CCXT registry")
        # The user only chooses a registry ID. No driver URLs, private credentials, or
        # signed currencies fallback are supplied to this public connector.
        self._client = getattr(ccxt, exchange)({
            "enableRateLimit": True,
            "timeout": 4000,
            "has": {"fetchCurrencies": False},
            "options": {"defaultType": "spot"},
        })
        if self._client.id != exchange:
            raise MarketError("CCXT returned a different exchange identity")
        self.exchange = exchange
        self.name = self._client.name if isinstance(self._client.name, str) else exchange
        self._all_spot = all_spot
        self._errors = (ccxt.BaseError, OSError, TimeoutError, ValueError)
        self._tick_size = ccxt.TICK_SIZE
        self._decimal_places = ccxt.DECIMAL_PLACES
        self._catalog_lock = asyncio.Lock()
        self._requests = asyncio.Semaphore(4)
        self._catalog_expires_at = 0.0
        self._catalog_retry_at = 0.0
        self._public_spot: dict[str, tuple[SpotIdentity, Mapping]] = {}
        self._verified_until = 0.0
        self._closed = False
        self.capabilities = MarketCapabilities(
            book_source_timestamp=False,
            catalog=self._supports("fetchMarkets"),
            candles=self._supports("fetchOHLCV"),
            batch_quotes=self._supports("fetchBidsAsks"),
            depth=self._supports("fetchOrderBook"),
            order_rules=self._client.precisionMode in (self._tick_size, self._decimal_places),
            historical_close=self._supports("fetchOHLCV") and "1m" in (self._client.timeframes or {}),
        )

    def _supports(self, operation: str) -> bool:
        # Public market data has to be delivered by the venue, including the candle clock.
        return self._client.has.get(operation) is True

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.close()

    async def _read(self, operation, *args, **kwargs):
        if self._closed:
            raise MarketError("Public connector has been closed")
        try:
            async with asyncio.timeout(8), self._requests:
                started = time.time()
                return await operation(*args, **kwargs), started
        except self._errors:
            raise MarketError(f"{self.exchange}: public request failed or timed out") from None

    async def _spot_markets(self) -> dict[str, tuple[SpotIdentity, Mapping]]:
        async with self._catalog_lock:
            now = time.monotonic()
            if now < self._catalog_expires_at:
                return self._public_spot
            if not self.capabilities.catalog or now < self._catalog_retry_at:
                raise MarketError(f"{self.exchange}: spot catalog unavailable")
            try:
                payload, _ = await self._read(self._client.load_markets, reload=bool(self._public_spot))
                rows = _mapping(payload)
                if len(rows) > _MAX_CATALOG_ROWS:
                    raise MarketError("Exchange catalog is too large")
                catalog = {}
                native_ids = set()
                for symbol, row in rows.items():
                    if (not isinstance(row, Mapping) or row.get("spot") is not True
                            or row.get("type") not in (None, "spot")
                            or row.get("active") is not True or row.get("contract") is True
                            or row.get("settle") is not None):
                        continue
                    base, quote, native = row.get("base"), row.get("quote"), row.get("id")
                    if not (valid_asset_code(base) and valid_asset_code(quote) and base != quote
                            and row.get("symbol") == symbol == f"{base}/{quote}"
                            and isinstance(native, str) and 0 < len(native) <= 128 and native.isprintable()):
                        continue
                    if native in native_ids:
                        raise MarketError("Exchange reports ambiguous native spot symbols")
                    native_ids.add(native)
                    catalog[symbol] = SpotIdentity(self.exchange, symbol, native, base, quote), row
                if not catalog:
                    raise MarketError("No explicitly active spot instruments")
            except MarketError:
                self._catalog_retry_at = time.monotonic() + _CATALOG_RETRY_SECONDS
                raise
            self._public_spot = catalog
            self._catalog_expires_at = time.monotonic() + _CATALOG_TTL
            return catalog

    async def verify(self) -> None:
        if time.monotonic() < self._verified_until:
            return
        if not (self.capabilities.catalog and self.capabilities.candles and self.capabilities.depth
                and {"5m", "15m"} <= set(self._client.timeframes or ())):
            raise MarketError(f"{self.exchange}: requires native spot markets, 5m/15m candles and order book")
        symbols = await self.spot_symbols()
        ranked = [f"BTC/{quote}" for quote in ("USDT", "USDC", "USD", "EUR") if f"BTC/{quote}" in symbols]
        ranked.extend(symbol for symbol in symbols if symbol.startswith("BTC/") and symbol not in ranked)
        for symbol in ranked[:3]:
            five, fifteen, book = await asyncio.gather(
                self.candles(symbol, "5m", 50), self.candles(symbol, "15m", 50), self.depth(symbol),
                return_exceptions=True,
            )
            for value in (five, fifteen, book):
                if isinstance(value, BaseException) and not isinstance(value, MarketError):
                    raise value
            if (isinstance(five, pd.DataFrame) and isinstance(fifteen, pd.DataFrame)
                    and isinstance(book, OrderBook) and min(len(five), len(fifteen)) >= 30
                    and 0 <= time.time() - book.observed_at <= DEFAULT_QUOTE_MAX_AGE):
                self._verified_until = time.monotonic() + _CATALOG_TTL
                return
        raise MarketError(f"{self.exchange}: no fresh BTC spot benchmark")

    async def spot_symbols(self) -> tuple[str, ...]:
        return tuple(sorted(await self._spot_markets()))

    async def _spot(self, symbol: str) -> tuple[SpotIdentity, Mapping]:
        match = (await self._spot_markets()).get(symbol)
        if match is None:
            raise MarketError(f"{self.exchange}: instrument is not an active spot pair")
        return match

    async def instrument_identity(self, symbol: str) -> SpotIdentity:
        return (await self._spot(symbol))[0]

    def _step(self, raw: object) -> Decimal:
        if self._client.precisionMode == self._tick_size:
            return _decimal(raw)
        if self._client.precisionMode == self._decimal_places and type(raw) is int and -30 <= raw <= 30:
            return Decimal(1).scaleb(-raw)
        raise MarketError("A fixed order increment is unavailable for this market")

    async def instrument_rules(self, symbol: str) -> InstrumentRules:
        identity, row = await self._spot(symbol)
        precision, limits = _mapping(row.get("precision")), _mapping(row.get("limits"))
        quantity, price, notional = (
            _mapping(limits.get(name) or {}) for name in ("amount", "price", "cost")
        )
        rules = InstrumentRules(
            self.exchange, symbol, identity.native_id, identity.base, identity.quote,
            self._step(precision.get("price")), self._step(precision.get("amount")),
            _decimal(quantity.get("min")), _optional_bound(quantity.get("max")),
            _optional_bound(price.get("min")), _optional_bound(price.get("max")),
            _optional_bound(notional.get("min")), _optional_bound(notional.get("max")),
        )
        for low, high in ((rules.min_price, rules.max_price), (rules.min_quantity, rules.max_quantity),
                          (rules.min_notional, rules.max_notional)):
            if low is not None and high is not None and low > high:
                raise MarketError("Inconsistent spot order limits")
        return rules

    async def universe(self, limit=50, min_quote_volume=500_000):
        listed = await self._spot_markets()
        if not self._supports("fetchTickers"):
            return []
        raw, _ = await self._read(self._client.fetch_tickers)
        volumes = {}
        for symbol, ticker in _mapping(raw).items():
            if symbol not in listed or listed[symbol][0].quote != "USDT" or not isinstance(ticker, Mapping):
                continue
            try:
                volume = _number(ticker.get("quoteVolume"))
            except (TypeError, ValueError, OverflowError):
                continue
            if volume >= min_quote_volume:
                volumes[symbol] = volume
        return sorted(volumes, key=lambda symbol: (-volumes[symbol], symbol))[:limit]

    async def depth(self, symbol: str) -> OrderBook:
        await self._spot(symbol)
        if not self.capabilities.depth:
            raise MarketError(f"{self.exchange}: spot order book unavailable")
        raw, started = await self._read(self._client.fetch_order_book, symbol)
        row = _mapping(raw)
        if row.get("symbol") not in (None, symbol):
            raise MarketError("Exchange returned a different order book instrument")
        at, source = _stamp(row.get("timestamp"), started)
        bid_levels, ask_levels = row.get("bids"), row.get("asks")
        if (not isinstance(bid_levels, list) or not isinstance(ask_levels, list)
                or not 1 <= len(bid_levels) <= 5000 or not 1 <= len(ask_levels) <= 5000):
            raise MarketError("Invalid public order book levels")
        bids = _book_levels(bid_levels[:_DEPTH_LEVELS], bids=True)
        asks = _book_levels(ask_levels[:_DEPTH_LEVELS], bids=False)
        if bids[0][0] > asks[0][0]:
            raise MarketError("Crossed spot order book")
        return OrderBook(symbol, self.exchange, bids, asks, at, source)

    async def quote(self, symbol):
        depth = await self.depth(symbol)
        bid, bid_size, ask, ask_size = map(float, (*depth.bids[0], *depth.asks[0]))
        return Quote(symbol, self.exchange, bid, ask, bid_size, ask_size, depth.observed_at, depth.source_at)

    def _ticker_quote(self, symbol: str, raw: object, started: float) -> Quote:
        row = _mapping(raw)
        if row.get("symbol") not in (None, symbol):
            raise MarketError("Exchange returned a different quote instrument")
        at, source = _stamp(row.get("timestamp"), started)
        bid, ask, bid_size, ask_size = (float(_decimal(row.get(key)))
                                        for key in ("bid", "ask", "bidVolume", "askVolume"))
        if bid > ask:
            raise MarketError("Crossed spot quote")
        return Quote(symbol, self.exchange, bid, ask, bid_size, ask_size, at, source)

    async def catalog_quotes(self, symbols):
        return await self.quotes(symbols, batch_only=True)

    async def radar_quotes(self) -> dict[str, Quote]:
        """One public all-spot snapshot. Never emulate batches with individual calls."""
        if self._supports("fetchBidsAsks"):
            fetch = self._client.fetch_bids_asks
        elif self._supports("fetchTickers"):
            fetch = self._client.fetch_tickers
        else:
            raise BatchQuotesUnavailable("No native all-spot bid/ask or ticker endpoint")
        catalog = await self._spot_markets()
        # Bybit shares instrument IDs between spot and derivatives. Its native
        # fetchTickers takes a market type even when symbols are omitted.
        kwargs = {"params": {"type": "spot"}} if self.exchange == "bybit" else {}
        raw, started = await self._read(fetch, **kwargs)
        rows = _mapping(raw)
        if len(rows) > _MAX_CATALOG_ROWS:
            raise MarketError("Too many public tickers")
        return await asyncio.to_thread(self._radar_rows, rows, catalog, started)

    def _radar_rows(self, rows: Mapping, catalog: Mapping, started: float) -> dict[str, Quote]:
        quotes = {}
        seen = set()
        for symbol, row in rows.items():
            if not isinstance(symbol, str) or symbol not in catalog:
                continue
            if symbol in seen:
                quotes.pop(symbol, None)
                continue
            seen.add(symbol)
            if (not isinstance(row, Mapping) or row.get("exchange", self.exchange) != self.exchange
                    or row.get("type") not in (None, "spot") or row.get("contract") is True
                    or row.get("spot") is False or row.get("settle") is not None):
                continue
            if self.exchange == "bybit":
                info = row.get("info", {})
                native_id = catalog[symbol][0].native_id
                if (not isinstance(info, Mapping) or info.get("category") not in (None, "spot")
                        or info.get("openInterestValue") is not None or info.get("symbol", native_id) != native_id):
                    continue
            try:
                quotes[symbol] = self._ticker_quote(symbol, row, started)
            except MarketError:
                continue
        return quotes

    async def quotes(self, symbols, *, require_catalog=False, batch_only=False):
        """One native batch for a market sweep. Selected instruments may also use depth."""
        requested = tuple(dict.fromkeys(symbols))
        if not requested:
            return {}
        catalog = await self._spot_markets()
        listed = [symbol for symbol in requested if symbol in catalog]
        if require_catalog and len(listed) != len(requested):
            raise MarketError("One or more requested spot instruments are unavailable")
        quotes = {}
        if self.capabilities.batch_quotes and listed:
            try:
                raw, started = await self._read(self._client.fetch_bids_asks, listed[:_BATCH_LIMIT])
                rows = _mapping(raw)
                for symbol in listed:
                    try:
                        quotes[symbol] = self._ticker_quote(symbol, rows.get(symbol), started)
                    except MarketError:
                        continue
            except MarketError:
                pass
        if batch_only:
            return {symbol: quote for symbol, quote in quotes.items() if quote.is_fresh()}
        missing = [symbol for symbol in listed if symbol not in quotes][:_BOOK_FALLBACK_LIMIT]
        result = await asyncio.gather(*(self.quote(symbol) for symbol in missing), return_exceptions=True)
        for symbol, quote in zip(missing, result, strict=True):
            if isinstance(quote, Quote):
                quotes[symbol] = quote
            elif not isinstance(quote, MarketError):
                raise quote
        return {symbol: quote for symbol, quote in quotes.items() if quote.is_fresh()}

    async def candles(self, symbol, tf, limit=100):
        if tf not in _INTERVALS or not 1 <= limit <= 298:
            raise ValueError("Unsupported timeframe or candle count")
        await self._spot(symbol)
        if not self.capabilities.candles or tf not in (self._client.timeframes or {}):
            raise MarketError("Exchange has no requested spot candle interval")
        body, started = await self._read(self._client.fetch_ohlcv, symbol, tf, limit=limit + 2)
        interval, cutoff = _INTERVALS[tf] * 1000, int(started * 1000)
        records = {}
        for raw in self._rows(body):
            if record := _candle(raw, interval, cutoff):
                if record[0] in records:
                    raise MarketError("Duplicate spot candle timestamp")
                records[record[0]] = record
        ordered = sorted(records)[-limit:]
        if (not ordered or cutoff - (ordered[-1] + interval) >= interval + 5000
                or any(right - left != interval for left, right in pairwise(ordered))):
            raise MarketError("Missing or stale spot candles")
        frame = pd.DataFrame((records[stamp] for stamp in ordered),
                             columns=pd.Index(["ts", "open", "high", "low", "close", "volume"]))
        frame["ts"] = pd.to_datetime(frame["ts"], unit="ms", utc=True)
        return frame

    async def historical_close(self, symbol: str, stamp: float) -> CandleClose:
        boundary = historical_minute_close(stamp)
        await self._spot(symbol)
        if not self.capabilities.historical_close:
            raise MarketError("Exchange has no public one-minute spot candles")
        start, cutoff = (boundary - 60) * 1000, boundary * 1000
        rows, _ = await self._read(self._client.fetch_ohlcv, symbol, "1m", since=start, limit=2)
        matches = [record for row in self._rows(rows)
                   if (record := _candle(row, 60_000, cutoff)) and record[0] == start and record[-1] > 0]
        if len(matches) != 1:
            raise MarketError("Verified historical one-minute close unavailable")
        return CandleClose(symbol, self.exchange, _decimal(matches[0][4]), float(boundary))
