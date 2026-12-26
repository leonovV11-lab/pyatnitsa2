"""Public spot market data from Binance and OKX."""

import asyncio
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from itertools import pairwise
from typing import TypeGuard

import aiohttp
import pandas as pd

SUPPORTED_EXCHANGES = {"binance": "Binance", "okx": "OKX"}
DEFAULT_QUOTE_MAX_AGE = 5.0
_ENDPOINTS = {"binance": "https://data-api.binance.vision", "okx": "https://www.okx.com"}
_INTERVALS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
_SYMBOL = re.compile(r"[A-Z0-9]+/USDT")
_OKX_CATALOG_PATH = "/api/v5/public/instruments"
_BINANCE_CATALOG_PATH = "/api/v3/exchangeInfo"
_OKX_DEPTH_PATH = "/api/v5/market/books"
_BINANCE_DEPTH_PATH = "/api/v3/depth"
_DEPTH_LEVELS = 20
_MAX_CATALOG_BYTES = 8 * 1024 * 1024
_MAX_DEPTH_BYTES = 128 * 1024
_MAX_CATALOG_ROWS = 10_000
_CATALOG_TTL = 300.0
_CATALOG_RETRY_SECONDS = 5.0
_LOG = logging.getLogger(__name__)


class MarketError(RuntimeError):
    """Market data is missing, invalid, or temporarily unavailable."""


@dataclass(frozen=True, slots=True)
class Quote:
    symbol: str
    exchange: str
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    observed_at: float
    source_at: float | None = None

    @property
    def time_quality(self) -> str:
        return "exchange" if self.source_at is not None else "request"

    def is_fresh(self, max_age=DEFAULT_QUOTE_MAX_AGE):
        return 0 <= time.time() - self.observed_at <= max_age


@dataclass(frozen=True, slots=True)
class MarketCapabilities:
    """Capabilities of the public spot client, before a live health check."""

    book_source_timestamp: bool
    catalog: bool = True
    candles: bool = True
    batch_quotes: bool = True
    depth: bool = True
    order_rules: bool = True
    historical_close: bool = True


@dataclass(frozen=True, slots=True)
class SpotIdentity:
    venue: str
    symbol: str
    native_id: str
    base: str
    quote: str


@dataclass(frozen=True, slots=True)
class CandleClose:
    symbol: str
    venue: str
    price: Decimal
    closed_at: float


def _decimal(value: object, *, allow_zero: bool = False) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, float, int, str)) or len(str(value)) > 65:
        raise MarketError("Invalid decimal market value")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise MarketError("Invalid decimal market value") from exc
    if not result.is_finite() or result < 0 or (not allow_zero and result == 0):
        raise MarketError("Invalid decimal market value")
    if result and not -30 <= result.adjusted() <= 30:
        raise MarketError("Decimal market value outside supported bounds")
    return result


def _optional_bound(value: object) -> Decimal | None:
    if value is None or value == "":
        return None
    return _decimal(value, allow_zero=True) or None


def _outside(value: Decimal, minimum: Decimal | None, maximum: Decimal | None) -> bool:
    return (minimum is not None and value < minimum) or (maximum is not None and value > maximum)


@dataclass(frozen=True, slots=True)
class InstrumentRules:
    """Venue-provided static spot limit-order rules; amounts use native currencies."""

    venue: str
    symbol: str
    native_id: str
    base: str
    quote: str
    tick_size: Decimal
    quantity_step: Decimal
    min_quantity: Decimal
    max_quantity: Decimal | None
    min_price: Decimal | None = None
    max_price: Decimal | None = None
    min_notional: Decimal | None = None
    max_notional: Decimal | None = None

    def align_limit(self, price: object, quantity: object) -> tuple[Decimal, Decimal]:
        """Floor the limit price and base quantity, then enforce static bounds."""
        with localcontext() as ctx:
            ctx.prec = 80
            price_on_grid = (_decimal(price) // self.tick_size) * self.tick_size
            quantity_on_grid = (_decimal(quantity) // self.quantity_step) * self.quantity_step
            if not price_on_grid or _outside(price_on_grid, self.min_price, self.max_price):
                raise MarketError("Limit price outside venue bounds")
            if not quantity_on_grid or _outside(quantity_on_grid, self.min_quantity, self.max_quantity):
                raise MarketError("Limit quantity outside venue bounds")
            if _outside(price_on_grid * quantity_on_grid, self.min_notional, self.max_notional):
                raise MarketError("Limit notional outside venue bounds")
        return price_on_grid, quantity_on_grid


@dataclass(frozen=True, slots=True)
class DepthExecution:
    quantity: Decimal
    average_price: Decimal
    worst_price: Decimal


@dataclass(frozen=True, slots=True)
class OrderBook:
    symbol: str
    venue: str
    bids: tuple[tuple[Decimal, Decimal], ...]
    asks: tuple[tuple[Decimal, Decimal], ...]
    observed_at: float
    source_at: float | None

    @property
    def time_quality(self) -> str:
        return "exchange" if self.source_at is not None else "request"

    def execution(self, quantity: object, *, side: str) -> DepthExecution:
        """Estimate an immediate base quantity fill from the verified snapshot."""
        if side not in ("buy", "sell"):
            raise MarketError("Invalid order book side")
        if not 0 <= time.time() - self.observed_at <= DEFAULT_QUOTE_MAX_AGE:
            raise MarketError("Order book is stale")
        levels = self.asks if side == "buy" else self.bids
        amount = remaining = _decimal(quantity)
        spent = Decimal(0)
        with localcontext() as ctx:
            ctx.prec = 80
            for price, size in levels:
                used = min(size, remaining)
                spent += used * price
                remaining -= used
                if remaining == 0:
                    return DepthExecution(amount, spent / amount, price)
        raise MarketError("Insufficient order book depth")


def _binance_limits(row: dict) -> dict:
    interesting = {"PRICE_FILTER", "LOT_SIZE", "MIN_NOTIONAL", "NOTIONAL"}
    filters = {}
    if not isinstance(raw := row.get("filters"), list):
        raise MarketError("Missing Binance filters")
    for entry in raw:
        if not isinstance(entry, dict) or not isinstance(kind := entry.get("filterType"), str):
            raise MarketError("Invalid Binance filter")
        if kind not in interesting:
            continue
        if kind in filters:
            raise MarketError("Duplicate Binance filter")
        filters[kind] = entry
    price_filter = filters.get("PRICE_FILTER", {})
    quantity_filter = filters.get("LOT_SIZE", {})
    min_notionals = [
        _decimal(filters[name].get("minNotional"), allow_zero=True)
        for name in ("MIN_NOTIONAL", "NOTIONAL") if name in filters
    ]
    return {
        "tick_size": _decimal(price_filter.get("tickSize")),
        "quantity_step": _decimal(quantity_filter.get("stepSize")),
        "min_quantity": _decimal(quantity_filter.get("minQty")),
        "max_quantity": _decimal(quantity_filter.get("maxQty")),
        "min_price": _optional_bound(price_filter.get("minPrice")),
        "max_price": _optional_bound(price_filter.get("maxPrice")),
        "min_notional": max(min_notionals, default=Decimal(0)) or None,
        "max_notional": _optional_bound(filters.get("NOTIONAL", {}).get("maxNotional")),
    }


def _order_rules(exchange: str, row: dict, base: str, quote: str, instrument: str) -> InstrumentRules:
    # OKX minSz and maxLmtSz are base quantities for spot. Its USD maxLmtAmt is not native quote notional.
    if exchange == "okx":
        limits = {
            "tick_size": _decimal(row.get("tickSz")),
            "quantity_step": _decimal(row.get("lotSz")),
            "min_quantity": _decimal(row.get("minSz")),
            "max_quantity": _optional_bound(row.get("maxLmtSz")),
        }
    else:
        limits = _binance_limits(row)
    rules = InstrumentRules(exchange, f"{base}/{quote}", instrument, base, quote, **limits)
    for low, high in (
        (rules.min_price, rules.max_price),
        (rules.min_quantity, rules.max_quantity),
        (rules.min_notional, rules.max_notional),
    ):
        if low is not None and high is not None and low > high:
            raise MarketError("Inconsistent order rules")
    return rules


def _book_levels(raw: object, *, bids: bool) -> tuple[tuple[Decimal, Decimal], ...]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= _DEPTH_LEVELS:
        raise MarketError("Invalid order book level count")
    levels = []
    for row in raw:
        if not isinstance(row, list) or len(row) < 2:
            raise MarketError("Invalid order book level")
        levels.append((_decimal(row[0]), _decimal(row[1])))
    if any((first[0] <= following[0] if bids else first[0] >= following[0])
           for first, following in pairwise(levels)):
        raise MarketError("Invalid order book level order")
    return tuple(levels)


def _number(value):
    if isinstance(value, bool):
        raise TypeError("Boolean market value")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite market value")
    return number


def valid_asset_code(value: object) -> TypeGuard[str]:
    # Binance lists some spot assets with Unicode names. Punctuation and control characters are not asset names.
    return isinstance(value, str) and 0 < len(value) <= 32 and value.isalnum() and value.upper() == value


def spot_identity(venue: str, symbol: str) -> SpotIdentity:
    """Construct the canonical spot symbol and native identity without claiming it is listed."""
    if venue not in SUPPORTED_EXCHANGES or not isinstance(symbol, str):
        raise MarketError("Unsupported spot market identity")
    base, separator, quote = symbol.partition("/")
    if not separator or not valid_asset_code(base) or not valid_asset_code(quote) or base == quote:
        raise MarketError("Invalid spot instrument symbol")
    native = f"{base}-{quote}" if venue == "okx" else f"{base}{quote}"
    return SpotIdentity(venue, symbol, native, base, quote)


def historical_minute_close(stamp: float) -> int:
    """Return the last UTC minute boundary at or before a real past timestamp."""
    try:
        at = _number(stamp)
    except (OverflowError, TypeError, ValueError) as exc:
        raise MarketError("Invalid historical valuation time") from exc
    if not 60 < at <= time.time():
        raise MarketError("Historical valuation time is not available")
    return int(at // 60) * 60


class Market:
    def __init__(self, session, exchange, *, all_spot=False):
        if exchange not in SUPPORTED_EXCHANGES:
            raise ValueError(f"Unsupported spot exchange: {exchange}")
        self.session = session
        self.exchange = exchange
        self.capabilities = MarketCapabilities(book_source_timestamp=exchange == "okx")
        self._all_spot = all_spot
        self._requests = asyncio.Semaphore(6)
        self._pace = asyncio.Lock()
        self._next_request = 0.0
        self._retry_at = 0.0
        self._catalog_lock = asyncio.Lock()
        self._catalog: dict[str, str] = {}
        self._rules: dict[str, InstrumentRules] = {}
        self._catalog_expires_at = 0.0
        self._catalog_retry_at = 0.0

    async def _get(self, path, **params):
        async with self._requests:
            async with self._pace:
                if time.monotonic() < self._retry_at:
                    raise MarketError(f"{self.exchange} market data is rate-limited")
                await asyncio.sleep(max(0, self._next_request - time.monotonic()))
                interval = 0.11 if self.exchange == "okx" else 0.04
                self._next_request = time.monotonic() + interval
            started = time.time()
            try:
                async with self.session.get(
                    _ENDPOINTS[self.exchange] + path,
                    params=params,
                    timeout=aiohttp.ClientTimeout(total=4),
                    allow_redirects=False,
                ) as response:
                    if response.status in (418, 429):
                        try:
                            delay = max(2.0, _number(response.headers.get("Retry-After", "5")))
                        except (OverflowError, TypeError, ValueError):
                            delay = 5.0
                        self._retry_at = max(self._retry_at, time.monotonic() + delay)
                    if response.status != 200:
                        raise MarketError(f"{self.exchange} {path}: HTTP {response.status}")
                    limit = None
                    if path in {_OKX_CATALOG_PATH, _BINANCE_CATALOG_PATH}:
                        limit = _MAX_CATALOG_BYTES
                    elif path in {_OKX_DEPTH_PATH, _BINANCE_DEPTH_PATH}:
                        limit = _MAX_DEPTH_BYTES
                    if limit is not None:
                        payload = bytearray()
                        async for chunk in response.content.iter_chunked(64 * 1024):
                            if len(payload) + len(chunk) > limit:
                                raise MarketError(f"{self.exchange} {path}: response exceeds its size limit")
                            payload.extend(chunk)
                        body = json.loads(payload)
                    else:
                        body = await response.json()
            except (TimeoutError, aiohttp.ClientError, ValueError, RecursionError) as exc:
                raise MarketError(f"{self.exchange} {path}: {type(exc).__name__}") from exc

        if self.exchange == "okx":
            if isinstance(body, dict) and str(body.get("code")) == "50011":
                self._retry_at = max(self._retry_at, time.monotonic() + 5.0)
            if not isinstance(body, dict) or str(body.get("code")) != "0":
                raise MarketError(f"{self.exchange} {path}: exchange rejected request")
            body = body.get("data")
        if isinstance(body, dict) and "code" in body:
            raise MarketError(f"{self.exchange} {path}: exchange rejected request")
        return body, started

    def _instrument(self, symbol):
        if not isinstance(symbol, str) or not _SYMBOL.fullmatch(symbol):
            raise ValueError("Expected a spot market symbol like BTC/USDT")
        return symbol.replace("/", "-" if self.exchange == "okx" else "")

    def _symbol(self, value):
        if not isinstance(value, str):
            return None
        if self.exchange == "okx":
            symbol = value.replace("-", "/")
        else:
            symbol = f"{value[:-4]}/USDT" if value.endswith("USDT") else ""
        return symbol if _SYMBOL.fullmatch(symbol) else None

    @staticmethod
    def _rows(body):
        if not isinstance(body, list):
            raise MarketError("Unexpected market data response shape")
        return body

    async def _read_catalog(self):
        if self.exchange == "okx":
            body, _ = await self._get(_OKX_CATALOG_PATH, instType="SPOT")
            rows = self._rows(body)
            base_key, quote_key, symbol_key, separator = "baseCcy", "quoteCcy", "instId", "-"
        else:
            body, _ = await self._get(_BINANCE_CATALOG_PATH, permissions="SPOT", symbolStatus="TRADING",
                                      showPermissionSets="false")
            rows = self._rows(body.get("symbols") if isinstance(body, dict) else None)
            base_key, quote_key, symbol_key, separator = "baseAsset", "quoteAsset", "symbol", ""
        if len(rows) > _MAX_CATALOG_ROWS:
            raise MarketError(f"{self.exchange} spot catalog exceeds its instrument limit")
        catalog = {}
        rules = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            if self.exchange == "okx":
                active = row.get("instType") == "SPOT" and row.get("state") == "live"
            else:
                active = row.get("status") == "TRADING" and row.get("isSpotTradingAllowed") is True
            if not active:
                continue
            base, quote, instrument = row.get(base_key), row.get(quote_key), row.get(symbol_key)
            if (valid_asset_code(base) and valid_asset_code(quote) and base != quote and isinstance(instrument, str)
                    and instrument == f"{base}{separator}{quote}"):
                symbol = f"{base}/{quote}"
                if symbol in catalog:
                    raise MarketError(f"{self.exchange} spot catalog contains a duplicate symbol")
                catalog[symbol] = instrument
                try:
                    rules[symbol] = _order_rules(self.exchange, row, base, quote, instrument)
                except MarketError:
                    _LOG.debug("Unusable %s order rules for %s", self.exchange, symbol)
        if not catalog or len(set(catalog.values())) != len(catalog):
            raise MarketError(f"{self.exchange} spot catalog is empty or ambiguous")
        return catalog, rules

    async def _spot_catalog(self):
        async with self._catalog_lock:
            now = time.monotonic()
            if now < self._catalog_expires_at:
                return self._catalog
            if now < self._catalog_retry_at:
                raise MarketError(f"{self.exchange} spot catalog is temporarily unavailable")
            try:
                self._catalog, self._rules = await self._read_catalog()
            except MarketError:
                self._catalog_retry_at = time.monotonic() + _CATALOG_RETRY_SECONDS
                raise
            self._catalog_expires_at = time.monotonic() + _CATALOG_TTL
            return self._catalog

    async def spot_symbols(self) -> tuple[str, ...]:
        """Return the sorted active public spot catalog, including non-USDT quotes."""
        return tuple(sorted(await self._spot_catalog()))

    async def instrument_rules(self, symbol: str) -> InstrumentRules:
        """Require verified native static rules when preparing an actionable size."""
        catalog = await self._spot_catalog()
        if symbol not in catalog or (rules := self._rules.get(symbol)) is None:
            raise MarketError(f"{self.exchange} {symbol}: verified order rules are unavailable")
        return rules

    async def instrument_identity(self, symbol: str) -> SpotIdentity:
        identity = spot_identity(self.exchange, symbol)
        if (await self._spot_catalog()).get(symbol) != identity.native_id:
            raise MarketError(f"{self.exchange} {symbol}: not in the active public spot catalog")
        return identity

    async def _instruments(self, symbols, *, require_catalog=False):
        if not (self._all_spot or require_catalog):
            return {symbol: self._instrument(symbol) for symbol in symbols}
        requested = tuple(symbols)
        if not requested:
            return {}
        catalog = await self._spot_catalog()
        instruments = {}
        for symbol in requested:
            if not isinstance(symbol, str) or symbol not in catalog:
                raise MarketError(f"{self.exchange} {symbol!r}: not in the active public spot catalog")
            instruments[symbol] = catalog[symbol]
        return instruments

    async def universe(self, limit=50, min_quote_volume=500_000):
        """Return USDT spot candidates ordered by 24-hour quote-currency volume."""
        if self.exchange == "okx":
            body, _ = await self._get("/api/v5/market/tickers", instType="SPOT")
            instrument_key, volume_key = "instId", "volCcy24h"
        else:
            body, _ = await self._get("/api/v3/ticker/24hr", type="MINI", symbolStatus="TRADING")
            instrument_key, volume_key = "symbol", "quoteVolume"
        volumes = {}
        for row in self._rows(body):
            if not isinstance(row, dict):
                continue
            symbol = self._symbol(row.get(instrument_key))
            if symbol is None:
                continue
            try:
                volume = _number(row.get(volume_key))
            except (OverflowError, TypeError, ValueError):
                continue
            if volume >= min_quote_volume:
                volumes[symbol] = volume
        return sorted(volumes, key=lambda symbol: volumes[symbol], reverse=True)[:limit]

    def _read_quote(self, row, symbol, started):
        source_at = None
        if self.exchange == "okx":
            market_time = _number(row.get("ts")) / 1000
            if market_time > time.time() + 1:
                raise ValueError("Future exchange timestamp")
            observed_at = min(started, market_time)
            source_at = market_time
            fields = ("bidPx", "askPx", "bidSz", "askSz")
        else:
            # Binance bookTicker omits source time. Age starts before the HTTP request.
            observed_at = started
            fields = ("bidPrice", "askPrice", "bidQty", "askQty")
        bid, ask, bid_size, ask_size = (_number(row.get(field)) for field in fields)
        if not 0 < bid <= ask or min(bid_size, ask_size) <= 0:
            raise ValueError("Invalid order book quote")
        quote = Quote(symbol, self.exchange, bid, ask, bid_size, ask_size, observed_at, source_at)
        if not quote.is_fresh():
            raise ValueError("Stale order book quote")
        return quote

    async def quote(self, symbol):
        """Requested symbol only, with available quantity at the best bid and ask."""
        instruments = await self._instruments((symbol,))
        instrument = instruments[symbol]
        if self.exchange == "okx":
            body, started = await self._get("/api/v5/market/ticker", instId=instrument)
            rows = self._rows(body)
        else:
            body, started = await self._get("/api/v3/ticker/bookTicker", symbol=instrument, symbolStatus="TRADING")
            rows = [body]
        quotes = self._parse_quotes(rows, instruments, started)
        if symbol not in quotes:
            raise MarketError(f"{self.exchange} {symbol}: no fresh order book quote")
        return quotes[symbol]

    async def depth(self, symbol: str) -> OrderBook:
        """Read bounded full-book levels from this spot venue with conservative freshness."""
        instrument = (await self._instruments((symbol,)))[symbol]
        source_at = None
        if self.capabilities.book_source_timestamp:
            rows, started = await self._get(_OKX_DEPTH_PATH, instId=instrument, sz=_DEPTH_LEVELS)
            rows = self._rows(rows)
            if len(rows) != 1 or not isinstance(book := rows[0], dict):
                raise MarketError(f"{self.exchange} {symbol}: invalid order book response")
            try:
                source_at = _number(book.get("ts")) / 1000
            except (OverflowError, TypeError, ValueError) as exc:
                raise MarketError(f"{self.exchange} {symbol}: invalid order book timestamp") from exc
            if source_at <= 0 or source_at > time.time() + 1:
                raise MarketError(f"{self.exchange} {symbol}: invalid order book timestamp")
        else:
            book, started = await self._get(_BINANCE_DEPTH_PATH, symbol=instrument, limit=_DEPTH_LEVELS)
            if not isinstance(book, dict):
                raise MarketError(f"{self.exchange} {symbol}: invalid order book response")
        stamp = min(started, source_at) if source_at is not None else started
        if not 0 <= time.time() - stamp <= DEFAULT_QUOTE_MAX_AGE:
            raise MarketError(f"{self.exchange} {symbol}: order book is stale")
        bids = _book_levels(book.get("bids"), bids=True)
        asks = _book_levels(book.get("asks"), bids=False)
        if bids[0][0] > asks[0][0]:
            raise MarketError(f"{self.exchange} {symbol}: crossed order book")
        return OrderBook(symbol, self.exchange, bids, asks, stamp, source_at)

    async def quotes(self, symbols, *, require_catalog=False):
        """Get a batch of fresh quotes and omit instruments without a usable book."""
        instruments = await self._instruments(symbols, require_catalog=require_catalog)
        if not instruments:
            return {}
        if self.exchange == "okx":
            body, started = await self._get("/api/v5/market/tickers", instType="SPOT")
        else:
            params = {"symbolStatus": "TRADING"}
            if len(instruments) <= 100:
                params["symbols"] = json.dumps(list(instruments.values()), separators=(",", ":"), ensure_ascii=False)
            body, started = await self._get("/api/v3/ticker/bookTicker", **params)
        return self._parse_quotes(self._rows(body), instruments, started)

    def _parse_quotes(self, rows, instruments, started):
        quotes = {}
        seen: set[str] = set()
        by_instrument = {instrument: symbol for symbol, instrument in instruments.items()}
        instrument_key = "instId" if self.exchange == "okx" else "symbol"
        for row in rows:
            if not isinstance(row, dict):
                continue
            instrument = row.get(instrument_key)
            if not isinstance(instrument, str) or instrument not in by_instrument:
                continue
            symbol = by_instrument[instrument]
            if instrument in seen:
                # Ambiguous snapshots must not silently keep the last row.
                quotes.pop(symbol, None)
                continue
            seen.add(instrument)
            try:
                quotes[symbol] = self._read_quote(row, symbol, started)
            except (OverflowError, TypeError, ValueError):
                _LOG.debug("Ignored unusable %s quote for %s", self.exchange, symbol)
        return quotes

    async def historical_close(self, symbol: str, stamp: float) -> CandleClose:
        """Read the last officially closed 1m candle before a trade-time valuation."""
        boundary = historical_minute_close(stamp)
        start_ms, end_ms = (boundary - 60) * 1000, boundary * 1000
        identity = await self.instrument_identity(symbol)
        if self.exchange == "okx":
            body, _ = await self._get(
                "/api/v5/market/history-candles", instId=identity.native_id, bar="1m", after=end_ms, limit=2,
            )
        else:
            body, _ = await self._get(
                "/api/v3/klines", symbol=identity.native_id, interval="1m",
                startTime=start_ms, endTime=end_ms - 1, limit=1,
            )
        matches = []
        for row in self._rows(body):
            try:
                if not isinstance(row, list) or str(row[0]) != str(start_ms):
                    continue
                if self.exchange == "okx" and str(row[8]) != "1":
                    continue
                if self.exchange == "binance" and str(row[6]) != str(end_ms - 1):
                    continue
                opening, high, low, close, volume = (_decimal(field) for field in row[1:6])
                if low <= min(opening, close) <= max(opening, close) <= high and volume > 0:
                    matches.append(close)
            except (IndexError, MarketError, TypeError, ValueError, OverflowError):
                continue
        if len(matches) != 1:
            raise MarketError(f"{self.exchange} {symbol}: verified historical close unavailable")
        return CandleClose(symbol, self.exchange, matches[0], float(boundary))

    async def candles(self, symbol, tf, limit=100):
        """Return a continuous, up-to-date UTC sequence of closed candles only."""
        if tf not in _INTERVALS or not 1 <= limit <= 298:
            raise ValueError("Unsupported timeframe or candle count")
        instrument = (await self._instruments((symbol,)))[symbol]
        if self.exchange == "okx":
            bar = tf.upper() if tf.endswith("h") else tf
            body, started = await self._get(
                "/api/v5/market/candles", instId=instrument, bar=bar, limit=limit + 2,
            )
        else:
            body, started = await self._get(
                "/api/v3/klines", symbol=instrument, interval=tf, limit=limit + 2,
            )

        interval_ms = _INTERVALS[tf] * 1000
        # Anchor to request start so a partial candle at a just-crossed boundary cannot slip in.
        cutoff = int(started * 1000)
        records = {}
        for raw in self._rows(body):
            try:
                if not isinstance(raw, list):
                    continue
                timestamp = int(raw[0])
                if timestamp <= 0 or timestamp % interval_ms or timestamp + interval_ms > cutoff:
                    continue
                if self.exchange == "okx" and str(raw[8]) != "1":
                    continue
                if self.exchange == "binance" and int(raw[6]) != timestamp + interval_ms - 1:
                    continue
                opening, high, low, closing, volume = map(_number, raw[1:6])
                if not 0 < low <= min(opening, closing) <= max(opening, closing) <= high or volume < 0:
                    continue
                records[timestamp] = (timestamp, opening, high, low, closing, volume)
            except (IndexError, TypeError, ValueError, OverflowError):
                continue

        ordered = sorted(records)[-limit:]
        if not ordered or cutoff - (ordered[-1] + interval_ms) >= interval_ms + 5000:
            raise MarketError(f"{self.exchange} {symbol} {tf}: candles missing or stale")
        if any(right - left != interval_ms for left, right in pairwise(ordered)):
            raise MarketError(f"{self.exchange} {symbol} {tf}: gap in closed candles")
        frame = pd.DataFrame(
            (records[timestamp] for timestamp in ordered),
            columns=pd.Index(["ts", "open", "high", "low", "close", "volume"]),
        )
        frame["ts"] = pd.to_datetime(frame["ts"], unit="ms", utc=True)
        return frame
