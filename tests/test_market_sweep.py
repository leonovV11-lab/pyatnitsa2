import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from live_telegram import MARKET_CHART_SOURCE
from market import MarketError, Quote
from market_sweep import EntryWatch, MarketSweep
from news_live import LiveMonitor, main
from strategies import EMPTY_ENTRY_RANGE, PRICE_OUTSIDE_RANGE, build_levels


def book(symbol, at, price=100):
    return Quote(symbol, "okx", price, price + 0.1, 5, 5, at, at)


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.sweep = MarketSweep("okx")
        self.symbol = "NEW/USDT"
        self.catalog = {"BTC/USDT", self.symbol}
        self.quote = book(self.symbol, 1000)
        self.observe(self.quote, 1000)

    def observe(self, q, at):
        return self.sweep.select(self.catalog, {self.symbol: q}, (), now=at)

    def test_rejected_quotes_do_not_pollute_history(self):
        for changes in ({"bid": 105}, {"bid_size": 0}, {"ask_size": float("nan")},
                        {"ask": float("inf")}, {"symbol": "OTHER/USDT"}, {"exchange": "binance"},
                        {"source_at": 1000}, {"observed_at": 1015}, {"observed_at": 1022}):
            result = self.observe(replace(book(self.symbol, 1021, 103), **changes), 1021)
            self.assertEqual(result.fresh, 0)
        wide = self.observe(replace(book(self.symbol, 1030, 104), ask=105), 1030)
        self.assertEqual((wide.fresh, wide.tight), (1, 0))
        self.assertEqual(self.observe(book(self.symbol, 1060, 101), 1060).extra, (self.symbol,))

    def test_short_recheck_and_expired_reference(self):
        self.assertFalse(self.observe(book(self.symbol, 1005, 107), 1005).extra)
        self.assertTrue(self.observe(book(self.symbol, 1060, 101), 1060).extra)
        self.assertFalse(self.observe(book(self.symbol, 1400, 103), 1400).extra)
        self.assertFalse(self.observe(book(self.symbol, 1460, 103.05), 1460).extra)
        self.sweep.select(set(), {}, (), now=1470)
        self.assertFalse(self.observe(book(self.symbol, 1520, 105), 1520).extra)

    def test_limit_ranking_benchmark_and_one_extra_per_asset(self):
        symbols = [f"A{i}/USDT" for i in range(21)] + ["A19/EUR", "Z/XYZ", "BTC/EUR", "BTC/USDT"]
        old = {s: book(s, 1000) for s in symbols}
        new = {s: book(s, 1060, 100 + i) for i, s in enumerate(symbols[:-2])}
        self.sweep.select(set(symbols), old, (), now=1000)
        result = self.sweep.select(set(symbols), new, ("A20/USDT",), now=1060)
        self.assertEqual(result.extra, ("A19/EUR", *(f"A{i}/USDT" for i in range(18, 3, -1))))
        self.assertEqual(result.rising, 21)

    def test_entry_recheck_expires_on_candle_boundary_or_stop(self):
        for price, at in ((101, 1200), (95, 1050)):
            self.sweep.waiting[self.symbol] = EntryWatch(100, 102, 95, 1200, 1000)
            self.assertFalse(self.observe(book(self.symbol, at, price), at).returned)
            self.assertFalse(self.sweep.waiting)

    def test_elapsed_time_is_between_observations_not_response_arrivals(self):
        self.assertTrue(self.observe(book(self.symbol, 1300, 101), 1300.5).extra)
        self.assertFalse(self.observe(book(self.symbol, 1601, 102), 1601.5).extra)
        self.assertTrue(self.observe(book(self.symbol, 1661, 103), 1661.5).extra)

    def test_infeasible_range_is_distinct_from_a_transient_price_miss(self):
        setup = {"reference": 100, "atr": 0.2, "stop": 99.5, "tp1": 100.5, "tp2": 101.25}
        with patch("market.time.time", return_value=1000):
            self.assertEqual(build_levels(setup, self.quote, 0.002), (None, EMPTY_ENTRY_RANGE))
            setup.update(atr=1, stop=98, tp1=102, tp2=105)
            self.assertEqual(build_levels(setup, book(self.symbol, 1000, 101), 0.002),
                             (None, PRICE_OUTSIDE_RANGE))


class MonitorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.symbols = ("BTC/USDT", *(f"P{i}/USDT" for i in range(180)))
        self.far = self.symbols[-1]
        self.venue = SimpleNamespace(exchange="okx", quote=AsyncMock(), spot_symbols=AsyncMock(return_value=self.symbols),
                                     universe=AsyncMock(return_value=[]), quotes=AsyncMock())
        options = SimpleNamespace(symbols=["BTC/USDT"], venue="okx")
        self.monitor = LiveMonitor(None, None, None, options, publisher=object(), technical_fee_rate=0.002,
                                   sessions=object(), all_pairs=True, markets={"okx": self.venue, "binance": self.venue})

    async def scan(self, at, price):
        self.venue.quotes.return_value = {self.far: book(self.far, at, price)}
        with patch("news_live.time.time", return_value=at):
            return await self.monitor.scan_symbols()

    async def test_extra_check_keeps_full_rotation_and_handles_api_failure(self):
        first = await self.scan(1000, 100)
        self.venue.quotes.assert_awaited_once_with(self.symbols)
        second = await self.scan(1060, 101)
        self.assertEqual(len(first), 64)
        self.assertEqual(len(second), 65)
        self.assertEqual(second[1], self.far)
        self.venue.quotes.side_effect = MarketError("Unavailable")
        last = await self.scan(1120, 102)
        self.assertIsNone(self.monitor.sweep_result)
        self.assertIn(self.far, last)
        self.assertEqual(set(first + second + last), set(self.symbols))
        self.assertEqual(self.venue.quotes.await_count, 3)

    async def test_changing_venue_resets_references(self):
        await self.scan(1000, 100)
        self.monitor.select_session_venue("binance")
        self.monitor.select_session_venue("okx")
        self.assertNotIn(self.far, await self.scan(1060, 103))

    async def test_return_to_an_eligible_price_earns_a_chart_check_even_during_a_decline(self):
        event = {"source": MARKET_CHART_SOURCE, "id": "id", "revision": "v1", "title": "test", "url": None}
        setup = {"symbol": self.far, "snapshot_5m_close": 900, "reference": 100,
                 "atr": 1, "stop": 98, "tp1": 102, "tp2": 105}
        with patch("market.time.time", return_value=1000), patch("news_live.emit"):
            result = await self.monitor.price_technical_setup(event, self.far, {"setup": setup},
                                                              book(self.far, 1000, 101), 0.001, None, None)
        self.assertEqual(result, (None, PRICE_OUTSIDE_RANGE))
        self.assertIn(self.far, self.monitor.sweep.waiting)
        self.assertIn(self.far, await self.scan(1060, 100))
        self.assertEqual(self.monitor.sweep_result.returned, 1)
        self.assertIn(self.far, self.monitor.sweep.waiting)
        self.assertIn(self.far, await self.scan(1120, 100))
        self.assertEqual(self.monitor.sweep_result.returned, 1)

    async def test_stop_cancels_watched_candle_even_on_regular_rotation(self):
        self.monitor.sweep.waiting[self.far] = EntryWatch(99, 100, 95, 1200, 1000)
        await self.scan(1050, 94)
        self.assertNotIn(self.far, await self.scan(1110, 101))
        draft = {"setup": {"snapshot_5m_close": 900}}
        with patch("news_live.prepare_chart_candidate", new=AsyncMock(return_value=(draft, ""))):
            candidates, rejected = await self.monitor.chart_setups([self.far])
            self.assertFalse(candidates)
            self.assertEqual(sum(rejected.values()), 1)
            draft["setup"]["snapshot_5m_close"] = 1200
            candidates, _ = await self.monitor.chart_setups([self.far])
            self.assertEqual(len(candidates), 1)

    async def test_manual_selection_and_other_venues_skip_bulk_request(self):
        self.monitor.sessions = None
        await self.scan(1000, 100)
        self.monitor.sessions = object()
        self.monitor.all_pairs = False
        self.assertEqual(await self.scan(1000, 100), ("BTC/USDT",))
        self.monitor.venue = "other"
        self.assertEqual(len(await self.scan(1060, 100)), 64)
        self.venue.quotes.assert_not_awaited()


class SessionDefaultsTests(unittest.TestCase):
    def test_auto_catalog_respects_manual_selection(self):
        for args, catalog in (([], False), (["--session-assistant"], True),
                              (["--session-assistant", "--symbols", "BTC/USDT"], False)):
            with (patch("sys.argv", ["news_live.py", "--report", *args]), patch("news_live.LiveJournal"),
                  patch("news_live.readiness_report") as report, patch("news_live.emit")):
                main()
                self.assertEqual(report.call_args.args[0].all_pairs, catalog)
