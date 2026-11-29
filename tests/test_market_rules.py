import unittest
from decimal import Decimal
from unittest.mock import patch

from test_market import Response, Session, binance_instrument, okx_instrument

from market import Market, MarketError

NOW = 1_800_000_010


class MarketRulesTests(unittest.IsolatedAsyncioTestCase):
    async def test_rules_are_scoped_to_the_market_and_use_binance_notional(self):
        instrument = {
            **binance_instrument("BTC", "USDT"),
            "filters": [
                {"filterType": "PRICE_FILTER", "tickSize": "0.05", "minPrice": "0", "maxPrice": "1000"},
                {"filterType": "LOT_SIZE", "stepSize": "0.01", "minQty": "0.02", "maxQty": "100"},
                {"filterType": "MIN_NOTIONAL", "minNotional": "10"},
                {"filterType": "NOTIONAL", "minNotional": "11", "maxNotional": "100"},
            ],
        }
        session = Session(Response({"symbols": [instrument]}))
        binance = Market(session, "binance", all_spot=True)
        okx = Market(Session(Response({"code": "0", "data": [{
            **okx_instrument("BTC", "USDT"),
            "tickSz": "0.01", "lotSz": "0.001", "minSz": "0.001", "maxLmtSz": "20",
        }]})), "okx", all_spot=True)
        self.assertEqual(await binance.spot_symbols(), ("BTC/USDT",))
        first, second = await binance.instrument_rules("BTC/USDT"), await okx.instrument_rules("BTC/USDT")
        self.assertEqual((first.venue, first.native_id, first.base, first.quote), ("binance", "BTCUSDT", "BTC", "USDT"))
        self.assertEqual((second.venue, second.native_id), ("okx", "BTC-USDT"))
        self.assertEqual((first.min_notional, first.max_notional), (Decimal(11), Decimal(100)))
        self.assertEqual(first.align_limit("101.09", "0.119"), (Decimal("101.05"), Decimal("0.11")))
        with self.assertRaisesRegex(MarketError, "notional"):
            first.align_limit("100.01", "0.109")
        with self.assertRaisesRegex(MarketError, "notional"):
            first.align_limit("101", "1")
        with self.assertRaisesRegex(MarketError, "quantity"):
            second.align_limit("100", "21")
        self.assertEqual(len(session.requests), 1)
        self.assertTrue(okx.capabilities.depth)
        self.assertTrue(okx.capabilities.book_source_timestamp)
        self.assertFalse(binance.capabilities.book_source_timestamp)

    async def test_market_without_verified_order_rules_remains_available_for_public_scan(self):
        market = Market(Session(Response({"symbols": [binance_instrument("BTC", "USDT")]})), "binance", all_spot=True)
        self.assertEqual(await market.spot_symbols(), ("BTC/USDT",))
        with self.assertRaisesRegex(MarketError, "order rules"):
            await market.instrument_rules("BTC/USDT")

    async def test_depth_uses_all_needed_levels_and_records_its_venue(self):
        okx_book = {"ts": str(NOW * 1000 - 1), "bids": [["99", "2", "0", "1"]],
                    "asks": [["100", "1", "0", "1"], ["104", "2", "0", "1"]]}
        session = Session(Response({"code": "0", "data": [okx_book]}))
        with patch("market.time.time", return_value=NOW):
            book = await Market(session, "okx").depth("BTC/USDT")
            size = book.execution("2", side="buy")
            self.assertEqual((size.quantity, size.average_price, size.worst_price),
                             (Decimal(2), Decimal(102), Decimal(104)))
            self.assertEqual(book.execution("1", side="sell").worst_price, Decimal(99))
            with self.assertRaisesRegex(MarketError, "Insufficient"):
                book.execution("4", side="buy")
        self.assertEqual((book.venue, book.symbol), ("okx", "BTC/USDT"))
        self.assertEqual(book.source_at, NOW - 0.001)
        self.assertTrue(session.requests[0][0].endswith("/api/v5/market/books"))
        self.assertEqual(session.requests[0][1]["params"], {"instId": "BTC-USDT", "sz": 20})
        with patch("market.time.time", return_value=NOW + 6), self.assertRaisesRegex(MarketError, "stale"):
            book.execution("1", side="buy")

    async def test_rejects_stale_crossed_or_misordered_depth(self):
        clean = {"ts": str(NOW * 1000 - 7000), "bids": [["99", "2"]], "asks": [["100", "1"]]}
        with patch("market.time.time", return_value=NOW):
            with self.assertRaisesRegex(MarketError, "stale"):
                await Market(Session(Response({"code": "0", "data": [clean]})), "okx").depth("BTC/USDT")
            for bad in (
                {"bids": [["100", "2"]], "asks": [["99", "1"]]},
                {"bids": [["99", "2"], ["99.5", "1"]], "asks": [["100", "1"]]},
            ):
                with self.assertRaisesRegex(MarketError, "order book"):
                    await Market(Session(Response(bad)), "binance").depth("BTC/USDT")
            binance = Market(Session(Response({"bids": [["99", "2"]], "asks": [["100", "1"]]})), "binance")
            binance_book = await binance.depth("BTC/USDT")
            self.assertIsNone(binance_book.source_at)
            self.assertEqual(binance_book.observed_at, NOW)
