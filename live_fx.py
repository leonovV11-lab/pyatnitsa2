"""Conservative spot currency conversions from one exchange catalog."""

import asyncio
import math
import time
from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import product

from market import (
    DEFAULT_QUOTE_MAX_AGE,
    CandleClose,
    Market,
    MarketError,
    Quote,
    _decimal,
    historical_minute_close,
    spot_identity,
    valid_asset_code,
)

_ONE = Decimal(1)
_BRIDGES = ("USDT", "USDC", "BTC", "ETH")


@dataclass(frozen=True, slots=True)
class FxLeg:
    symbol: str
    native_id: str
    inverted: bool


@dataclass(frozen=True, slots=True)
class FxRates:
    venue: str
    base: str
    quote: str
    sell_rate: Decimal
    buy_rate: Decimal
    observed_at: float
    time_quality: str
    legs: tuple[FxLeg, ...]


@dataclass(frozen=True, slots=True)
class HistoricalRate:
    venue: str
    asset: str
    quote: str
    rate: Decimal
    observed_at: float
    legs: tuple[FxLeg, ...]


def _assets(base: str, quote: str) -> None:
    if not valid_asset_code(base) or not valid_asset_code(quote):
        raise MarketError("Invalid conversion assets")


def _legs(venue: str, listed: set[str], base: str, quote: str) -> tuple[FxLeg, ...]:
    choices = ((f"{base}/{quote}", False), (f"{quote}/{base}", True))
    return tuple(FxLeg(symbol, spot_identity(venue, symbol).native_id, inverted)
                 for symbol, inverted in choices if symbol in listed)


def _paths(venue: str, listed: set[str], base: str, quote: str) -> list[tuple[FxLeg, ...]]:
    paths: list[tuple[FxLeg, ...]] = [(leg,) for leg in _legs(venue, listed, base, quote)]
    for bridge in _BRIDGES:
        if bridge not in (base, quote):
            paths.extend(product(_legs(venue, listed, base, bridge), _legs(venue, listed, bridge, quote)))
    return paths


def _quote_rates(book: Quote, venue: str, leg: FxLeg, now: float) -> tuple[Decimal, Decimal]:
    if (book.symbol != leg.symbol or book.exchange != venue
            or not 0 <= now - book.observed_at <= DEFAULT_QUOTE_MAX_AGE):
        raise MarketError("Conversion quote is stale or from another market")
    if book.source_at is not None and (
        not math.isfinite(book.source_at)
        or not book.observed_at <= book.source_at <= now
        or now - book.source_at > DEFAULT_QUOTE_MAX_AGE
    ):
        raise MarketError("Invalid conversion exchange timestamp")
    bid, ask = _decimal(book.bid), _decimal(book.ask)
    if bid > ask:
        raise MarketError("Invalid conversion spread")
    _decimal(book.bid_size)
    _decimal(book.ask_size)
    return (_ONE / ask, _ONE / bid) if leg.inverted else (bid, ask)


def _rates(books: dict[str, Quote], venue: str, base: str, quote: str, at: float,
           legs: tuple[FxLeg, ...]) -> FxRates:
    sell = buy = _ONE
    observed_at = at
    quality = "exchange"
    with localcontext() as ctx:
        ctx.prec = 80
        for leg in legs:
            book = books.get(leg.symbol)
            if book is None:
                raise MarketError("Conversion quote unavailable")
            bid, ask = _quote_rates(book, venue, leg, at)
            sell *= bid
            buy *= ask
            observed_at = min(observed_at, book.observed_at)
            if book.time_quality == "request":
                quality = "request"
    return FxRates(venue, base, quote, sell, buy, observed_at, quality, legs)


class FxConverter:
    def __init__(self, market: Market):
        self.market = market

    async def rates(self, base: str, quote: str) -> FxRates:
        """Return top-of-book sell proceeds and buy cost per unit of base."""
        _assets(base, quote)
        venue = self.market.exchange
        if base == quote:
            return FxRates(venue, base, quote, _ONE, _ONE, time.time(), "identity", ())
        paths = _paths(venue, set(await self.market.spot_symbols()), base, quote)
        if not paths:
            raise MarketError("No listed conversion route")
        symbols = tuple(dict.fromkeys(leg.symbol for path in paths for leg in path))
        books = await self.market.quotes(symbols, require_catalog=True)
        now = time.time()
        for path in paths:
            try:
                return _rates(books, venue, base, quote, now, path)
            except MarketError:
                continue
        raise MarketError("No fresh verified conversion rate")

    async def quote_per_usdt(self, quote: str) -> Decimal:
        """Return conservative quote units received per USDT sold."""
        return (await self.rates("USDT", quote)).sell_rate

    async def historical_rate(self, asset: str, quote: str, stamp: float) -> HistoricalRate:
        """Value an asset at the last completed public trading minute, at or before the fill."""
        _assets(asset, quote)
        venue = self.market.exchange
        boundary = float(historical_minute_close(stamp))
        if asset == quote:
            return HistoricalRate(venue, asset, quote, _ONE, boundary, ())
        paths = _paths(venue, set(await self.market.spot_symbols()), asset, quote)
        loaded: dict[str, CandleClose | None] = {}

        async def close(symbol: str) -> CandleClose | None:
            try:
                return await self.market.historical_close(symbol, stamp)
            except MarketError:
                return None

        for path in paths:
            missing = [leg.symbol for leg in path if leg.symbol not in loaded]
            candles = await asyncio.gather(*(close(symbol) for symbol in missing))
            loaded.update(zip(missing, candles, strict=True))
            with localcontext() as ctx:
                ctx.prec = 80
                value = _ONE
                for leg in path:
                    mark = loaded[leg.symbol]
                    if mark is None or (mark.symbol, mark.venue, mark.closed_at) != (leg.symbol, venue, boundary):
                        break
                    price = _decimal(mark.price)
                    value *= _ONE / price if leg.inverted else price
                else:
                    return HistoricalRate(venue, asset, quote, value, boundary, path)
        raise MarketError("No verified historical conversion at the execution time")
