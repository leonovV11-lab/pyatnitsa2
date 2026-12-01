import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, Mock, patch

from test_market import Response, Session, binance_instrument, okx_instrument, okx_quote

from live_fx import FxConverter
from market import CandleClose, Market, MarketError, Quote, spot_identity

NOW = 1_799_999_995.0
FILL = 1_799_999_973.5
CLOSE = 1_799_999_940.0
OPEN_MS = int((CLOSE - 60) * 1000)
CLOSE_MS = int(CLOSE * 1000)


def market_for(exchange, listed, quotes=()):
    market = Mock(spec=Market, exchange=exchange)
    market.spot_symbols = AsyncMock(return_value=tuple(listed))
    market.quotes = AsyncMock(return_value={quote.symbol: quote for quote in quotes})
    market.historical_close = AsyncMock()
    return market


def spot(symbol, bid, ask, *, venue="okx", at=NOW, source=None):
    return Quote(symbol, venue, bid, ask, 10, 20, at, source_at=source)


class FxConverterTests(unittest.IsolatedAsyncioTestCase):
    async def test_directional_conversion_and_no_stablecoin_parity_assumption(self):
        market = market_for("okx", ["USDC/USDT"], [spot("USDC/USDT", 0.96, 0.97, source=NOW)])
        with patch("live_fx.time.time", return_value=NOW):
            converter = FxConverter(market)
            result = await converter.rates("USDC", "USDT")
            self.assertEqual((result.sell_rate, result.buy_rate), (Decimal("0.96"), Decimal("0.97")))
            self.assertEqual(result.time_quality, "exchange")
            self.assertEqual(result.observed_at, NOW)
            self.assertAlmostEqual(await converter.quote_per_usdt("USDC"), 1 / Decimal("0.97"), places=25)
            with self.assertRaises(MarketError):
                await converter.rates("DAI", "USDT")
            self.assertEqual(await converter.quote_per_usdt("USDT"), Decimal(1))

    async def test_two_leg_route_rejects_other_venue_or_old_quote_without_crossing_pairs(self):
        listed = ["BTC/USDT", "ETH/BTC", "ETH/USDT"]
        quotes = [
            spot("ETH/USDT", 1, 2, venue="binance"),
            spot("ETH/BTC", 0.03, 0.031, at=NOW - 1, source=NOW - 1),
            spot("BTC/USDT", 100000, 100100, at=NOW - 2),
        ]
        market = market_for("okx", listed, quotes)
        with patch("live_fx.time.time", return_value=NOW):
            result = await FxConverter(market).rates("ETH", "USDT")
            self.assertEqual((result.sell_rate, result.buy_rate), (Decimal(3000), Decimal("3103.100")))
            self.assertEqual(tuple(leg.symbol for leg in result.legs), ("ETH/BTC", "BTC/USDT"))
            self.assertEqual(result.observed_at, NOW - 2)
            self.assertEqual(result.time_quality, "request")
            self.assertTrue(market.quotes.await_args.kwargs["require_catalog"])
            market.quotes.return_value["BTC/USDT"] = spot("BTC/USDT", 100000, 100100, at=NOW - 6)
            with self.assertRaises(MarketError):
                await FxConverter(market).rates("ETH", "USDT")

    async def test_history_values_use_only_last_closed_minute_in_same_market(self):
        market = market_for("okx", ["BNB/USDT", "BTC/USDT"])
        values = {
            "BNB/USDT": CandleClose("BNB/USDT", "okx", Decimal(50), CLOSE),
            "BTC/USDT": CandleClose("BTC/USDT", "okx", Decimal(10000), CLOSE),
        }

        async def historical(symbol, stamp):
            self.assertEqual(stamp, FILL)
            return values[symbol]

        market.historical_close.side_effect = historical
        with patch("live_fx.time.time", return_value=NOW):
            result = await FxConverter(market).historical_rate("BNB", "BTC", FILL)
            self.assertEqual(result.rate, Decimal("0.005"))
            self.assertEqual(result.observed_at, CLOSE)
            values["BNB/USDT"] = CandleClose("BNB/USDT", "okx", Decimal(50), CLOSE + 60)
            with self.assertRaises(MarketError):
                await FxConverter(market).historical_rate("BNB", "BTC", FILL)
            values["BNB/USDT"] = CandleClose("BNB/USDT", "binance", Decimal(50), CLOSE)
            with self.assertRaises(MarketError):
                await FxConverter(market).historical_rate("BNB", "BTC", FILL)


class MarketConnectorContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_okx_resolves_native_instrument_validates_source_clock_and_historical_parameters(self):
        session = Session(
            Response({"code": "0", "data": [okx_instrument("BTC", "USDT")]}),
            Response({"code": "0", "data": [okx_quote("BTC-USDT", NOW - 1)]}),
            Response({"code": "0", "data": [[str(OPEN_MS), "99", "101", "98", "100", "2", "1", "1", "1"]]}),
        )
        market = Market(session, "okx")
        self.assertEqual(await market.instrument_identity("BTC/USDT"), spot_identity("okx", "BTC/USDT"))
        with patch("market.time.time", return_value=NOW):
            quote = (await market.quotes(("BTC/USDT",), require_catalog=True))["BTC/USDT"]
            self.assertEqual((quote.time_quality, quote.source_at), ("exchange", NOW - 1))
            self.assertEqual(await market.historical_close("BTC/USDT", FILL),
                             CandleClose("BTC/USDT", "okx", Decimal(100), CLOSE))
        self.assertTrue(market.capabilities.book_source_timestamp)
        self.assertEqual(session.requests[-1][1]["params"],
                         {"instId": "BTC-USDT", "bar": "1m", "after": CLOSE_MS, "limit": 2})

    async def test_binance_resolves_unicode_and_rejects_unclosed_or_wrong_period_history(self):
        symbol = "币安人生/USDC"
        raw_book = {"symbol": "币安人生USDC", "bidPrice": "99", "askPrice": "100", "bidQty": "2", "askQty": "2"}
        row = [OPEN_MS, "99", "101", "98", "100", "2", CLOSE_MS - 1]
        future = [CLOSE_MS, "99", "101", "98", "100", "2", CLOSE_MS + 59999]
        session = Session(
            Response({"symbols": [binance_instrument("币安人生", "USDC")]}), Response([raw_book]),
            Response([row]), Response([future]),
        )
        market = Market(session, "binance")
        self.assertEqual((await market.instrument_identity(symbol)).native_id, "币安人生USDC")
        with patch("market.time.time", return_value=NOW):
            quote = (await market.quotes((symbol,), require_catalog=True))[symbol]
            self.assertEqual((quote.time_quality, quote.source_at, quote.observed_at), ("request", None, NOW))
            self.assertEqual((await market.historical_close(symbol, FILL)).closed_at, CLOSE)
            with self.assertRaises(MarketError):
                await market.historical_close(symbol, FILL)
        self.assertFalse(market.capabilities.book_source_timestamp)
        self.assertEqual(session.requests[-1][1]["params"],
                         {"symbol": "币安人生USDC", "interval": "1m", "startTime": OPEN_MS,
                          "endTime": CLOSE_MS - 1, "limit": 1})
