import time
import unittest
from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from live_ccxt_market import CcxtMarket, resolve_ccxt_exchange
from market import MarketError

_BTC = {
    "symbol": "BTC/USD", "id": "XXBTZUSD", "base": "BTC", "quote": "USD",
    "type": "spot", "spot": True, "active": True, "contract": False,
    "precision": {"price": 0.1, "amount": 0.00001},
    "limits": {"amount": {"min": 0.0001}, "cost": {"min": 1}},
}


class CcxtMarketTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("live_ccxt_market.time.time", return_value=1_800_000_123.0))
        btc = deepcopy(_BTC)
        inactive = {**btc, "symbol": "OLD/USD", "id": "OLDUSD", "base": "OLD", "active": False}
        future = {**btc, "symbol": "BTC/USD:USD", "contract": True, "settle": "USD", "spot": False}
        self.client = SimpleNamespace(
            id="kraken", name="Kraken", precisionMode=4,
            has={"fetchMarkets": True, "fetchOrderBook": True, "fetchOHLCV": True, "fetchBidsAsks": True},
            timeframes={"1m": "1", "5m": "5", "15m": "15"},
            load_markets=AsyncMock(return_value={row["symbol"]: row for row in (btc, inactive, future)}),
            fetch_order_book=AsyncMock(return_value={"symbol": "BTC/USD", "bids": [[100, 1]], "asks": [[101, 2]]}),
            fetch_bids_asks=AsyncMock(return_value={"BTC/USD": {
                "symbol": "BTC/USD", "ask": 101, "bid": 100, "askVolume": 2, "bidVolume": 1,
            }}),
            fetch_ohlcv=AsyncMock(side_effect=self.candles), close=AsyncMock(),
        )
        self.builder = Mock(return_value=self.client)
        lib = SimpleNamespace(exchanges=["kraken", "gate", "cryptocom"], TICK_SIZE=4, DECIMAL_PLACES=2,
                              BaseError=RuntimeError, kraken=self.builder)
        self.library = lib
        self.enterContext(patch("live_ccxt_market._library", return_value=lib))

    @staticmethod
    async def candles(symbol, timeframe, *, since=None, limit=None):
        step = {"1m": 60_000, "5m": 300_000, "15m": 900_000}[timeframe]
        boundary = int(time.time() * 1000) // step * step
        begin = since if since is not None else boundary - 50 * step
        return [[stamp, 100, 102, 99, 101, 4] for stamp in range(begin, boundary + 1, step)][
            :limit if since is not None else None
        ]

    async def test_native_spot_identity_precision_quotes_and_verification(self):
        self.assertEqual(resolve_ccxt_exchange("Kraken"), "kraken")
        self.assertEqual(resolve_ccxt_exchange("Gate.io"), "gate")
        self.assertEqual(resolve_ccxt_exchange("Crypto.com"), "cryptocom")
        for value in ("https://kraken.com", "127.0.0.1", "__dict__", "missing"):
            self.assertIsNone(resolve_ccxt_exchange(value))
        market = CcxtMarket("kraken")
        await market.verify()
        self.assertEqual(await market.spot_symbols(), ("BTC/USD",))
        rules = await market.instrument_rules("BTC/USD")
        self.assertEqual(rules.native_id, "XXBTZUSD")
        self.assertEqual((rules.min_notional, rules.quantity_step), (Decimal(1), Decimal("0.00001")))
        quote = (await market.quotes(("BTC/USD",)))["BTC/USD"]
        self.assertEqual((quote.bid, quote.ask_size, quote.time_quality), (100, 2, "request"))
        with self.assertRaises(MarketError):
            await market.quote("BTC/USD:USD")
        self.assertNotIn("apiKey", self.builder.call_args.args[0])
        self.assertFalse(self.builder.call_args.args[0]["has"]["fetchCurrencies"])
        await market.close()
        self.client.close.assert_awaited_once()

    async def test_catalog_batch_never_falls_back_to_individual_books(self):
        market = CcxtMarket("kraken")
        self.assertIn("BTC/USD", await market.catalog_quotes(("BTC/USD",)))
        self.client.fetch_bids_asks.return_value = {}
        self.assertEqual(await market.quotes(("BTC/USD",), batch_only=True), {})
        self.client.fetch_bids_asks.side_effect = RuntimeError("batch unavailable")
        self.assertEqual(await market.quotes(("BTC/USD",), batch_only=True), {})
        self.client.has["fetchBidsAsks"] = "emulated"
        self.assertEqual(await CcxtMarket("kraken").catalog_quotes(("BTC/USD",)), {})
        self.assertEqual(self.client.fetch_bids_asks.await_count, 3)
        self.client.fetch_order_book.assert_not_awaited()

    async def test_incomplete_quotes_fall_back_to_depth_and_stale_books_fail(self):
        market = CcxtMarket("kraken")
        self.client.fetch_bids_asks.return_value["BTC/USD"]["askVolume"] = None
        quote = (await market.quotes(("BTC/USD",)))["BTC/USD"]
        self.assertEqual(quote.ask_size, 2)
        self.client.fetch_order_book.return_value["timestamp"] = int((time.time() - 15) * 1000)
        with self.assertRaises(MarketError):
            await market.depth("BTC/USD")
        self.client.fetch_order_book.return_value["timestamp"] = int((time.time() + 1) * 1000)
        with self.assertRaises(MarketError):
            await market.depth("BTC/USD")
        self.client.fetch_order_book.return_value["timestamp"] = None
        self.client.fetch_order_book.return_value["asks"] = [[98, 1]]
        with self.assertRaises(MarketError):
            await market.depth("BTC/USD")

    async def test_radar_uses_one_unfiltered_native_call_and_no_per_pair_retry(self):
        for i in range(1050):
            symbol = f"A{i}/USD"
            self.client.load_markets.return_value[symbol] = {
                **_BTC, "symbol": symbol, "base": f"A{i}", "id": f"A{i}USD",
            }
            self.client.fetch_bids_asks.return_value[symbol] = {
                "symbol": symbol, "ask": 11, "bid": 10, "bidVolume": 2, "askVolume": 1,
            }
        self.client.fetch_bids_asks.return_value["A1/USD"]["bidVolume"] = 0
        self.client.fetch_bids_asks.return_value["A2/USD"]["symbol"] = "A3/USD"
        self.client.fetch_bids_asks.return_value["A4/USD"]["timestamp"] = (time.time() - 6) * 1000
        self.client.fetch_bids_asks.return_value["A5/USD"]["ask"] = 9
        self.client.fetch_bids_asks.return_value["A6/USD"]["type"] = "swap"
        self.client.fetch_bids_asks.return_value["A7/USD"]["exchange"] = "other"
        self.client.fetch_bids_asks.return_value["A8/USD"]["askVolume"] = None
        self.client.fetch_bids_asks.return_value["A9/USD"]["ask"] = float("inf")
        self.client.has["fetchTickers"] = True
        self.client.fetch_tickers = AsyncMock()
        market = CcxtMarket("kraken")
        books = await market.radar_quotes()
        self.assertEqual(len(books), 1051 - 8)
        self.assertIn("A1049/USD", books)
        self.client.fetch_bids_asks.assert_awaited_once_with()
        self.client.fetch_bids_asks.side_effect = RuntimeError("no feed")
        with self.assertRaises(MarketError):
            await market.radar_quotes()
        self.client.fetch_tickers.assert_not_awaited()
        self.client.fetch_order_book.assert_not_awaited()

    async def test_radar_bybit_selects_spot_without_emulation_or_derivatives(self):
        self.client.id = "bybit"
        self.client.has.update(fetchBidsAsks="emulated", fetchTickers=True)
        self.library.exchanges.append("bybit")
        self.library.bybit = self.builder
        self.client.load_markets.return_value["BTC/USD"]["id"] = "BTCUSD"
        row = {**self.client.fetch_bids_asks.return_value["BTC/USD"], "info": {"symbol": "BTCUSD"}}
        self.client.fetch_tickers = AsyncMock(return_value={"BTC/USD": row})
        market = CcxtMarket("bybit")
        self.assertIn("BTC/USD", await market.radar_quotes())
        self.client.fetch_tickers.assert_awaited_once_with(params={"type": "spot"})
        for info in ({"symbol": "ETHUSD"}, {"symbol": "BTCUSD", "openInterestValue": "0"},
                     {"symbol": "BTCUSD", "category": "linear"}):
            row["info"] = info
            self.assertEqual(await market.radar_quotes(), {})
        self.client.fetch_bids_asks.assert_not_awaited()
        self.client.fetch_order_book.assert_not_awaited()

    async def test_radar_rejects_emulated_endpoints_without_scanning_books(self):
        self.client.has.update(fetchBidsAsks="emulated", fetchTickers="emulated")
        market = CcxtMarket("kraken")
        with self.assertRaisesRegex(MarketError, "native"):
            await market.radar_quotes()
        self.client.fetch_bids_asks.assert_not_awaited()
        self.client.fetch_order_book.assert_not_awaited()

    async def test_unknown_rules_do_not_claim_an_executable_grid(self):
        self.client.precisionMode = 3
        market = CcxtMarket("kraken")
        self.assertEqual(await market.spot_symbols(), ("BTC/USD",))
        with self.assertRaises(MarketError):
            await market.instrument_rules("BTC/USD")

    async def test_spot_verification_requires_native_intervals_and_continuous_benchmark(self):
        self.client.timeframes.pop("15m")
        market = CcxtMarket("kraken")
        with self.assertRaisesRegex(MarketError, "requires native spot"):
            await market.verify()
        self.client.load_markets.assert_not_awaited()
        self.client.timeframes["15m"] = "15"
        self.client.fetch_ohlcv.side_effect = None
        self.client.fetch_ohlcv.return_value = []
        with self.assertRaisesRegex(MarketError, "no fresh BTC spot benchmark"):
            await market.verify()

    async def test_liquidity_priority_uses_only_valid_reported_usdt_spot_volume(self):
        btc_usdt = {**_BTC, "symbol": "BTC/USDT", "quote": "USDT", "id": "BTCUSDT"}
        eth_usdt = {**btc_usdt, "symbol": "ETH/USDT", "base": "ETH", "id": "ETHUSDT"}
        sol_usdt = {**btc_usdt, "symbol": "SOL/USDT", "base": "SOL", "id": "SOLUSDT"}
        self.client.load_markets.return_value.update({row["symbol"]: row for row in (btc_usdt, eth_usdt, sol_usdt)})
        self.client.has["fetchTickers"] = True
        self.client.fetch_tickers = AsyncMock(return_value={
            "ETH/USDT": {"quoteVolume": 800_000},
            "BTC/USDT": {"quoteVolume": 2_000_000},
            "SOL/USDT": {"quoteVolume": None},
            "BTC/USD": {"quoteVolume": 50_000_000},
            "BTC/USDT:USDT": {"quoteVolume": 50_000_000},
        })
        market = CcxtMarket("kraken")
        self.assertEqual(await market.universe(limit=2), ["BTC/USDT", "ETH/USDT"])
        self.assertEqual(await market.universe(limit=1, min_quote_volume=900_000), ["BTC/USDT"])
        market_list = self.client.load_markets.return_value
        market_list["ETH/USDT"] = {**eth_usdt, "id": "BTCUSDT"}
        ambiguous = CcxtMarket("kraken")
        with self.assertRaisesRegex(MarketError, "ambiguous native"):
            await ambiguous.spot_symbols()
        with self.assertRaisesRegex(MarketError, "spot catalog unavailable"):
            await ambiguous.spot_symbols()

    async def test_only_closed_aligned_bars_and_exact_historical_minute(self):
        market = CcxtMarket("kraken")
        bars = await market.candles("BTC/USD", "5m", 50)
        self.assertEqual(len(bars), 50)
        self.assertLess(float(bars.iloc[-1]["ts"].timestamp()), time.time() // 300 * 300)
        minute = await market.historical_close("BTC/USD", time.time() - 301)
        self.assertEqual(minute.price, Decimal(101))
        w = await self.candles("BTC/USD", "5m")
        self.client.fetch_ohlcv.side_effect = None
        self.client.fetch_ohlcv.return_value = w[:-3] + w[-2:]
        with self.assertRaises(MarketError):
            await market.candles("BTC/USD", "5m", 50)
        with self.assertRaises(MarketError):
            await market.historical_close("BTC/USD", time.time() // 300 * 300 - 119)
