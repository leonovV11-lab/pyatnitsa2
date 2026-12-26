"""Offline checks for session-bound, retrospective spot observations."""

import asyncio
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

from live_ccxt_market import BatchQuotesUnavailable, CcxtMarket
from live_market_radar import MarketRadar
from market import Market, MarketError, Quote

_START = 1_800_000_000.0
_BTC = "BTC/USDT"


class RadarTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.elapsed = 0.0
        self.market = Mock(spec=Market, exchange="okx")
        self.market.spot_symbols = AsyncMock(return_value=(_BTC,))
        self.market.quotes = AsyncMock(side_effect=self.quotes)
        self.active = (1, self.market)
        self.radar = MarketRadar(0.001, clock=self.now, monotonic=lambda: self.elapsed, sleep=self.sleep)
        self.snapshots = {}
        self.calls = []
        self.alerts = []
        self.after = lambda: None
        self.change = lambda q: q

    def now(self):
        return _START + self.elapsed

    def quotes(self, symbols, *, require_catalog):
        self.calls.append(self.elapsed)
        return {s: self.change(Quote(s, self.market.exchange, 99.99, 100, 1, 1, self.now(), self.now()))
                for s in symbols}

    async def sleep(self, seconds):
        self.assertGreater(seconds, 0)
        if self.active:
            sid, market = self.active
            self.snapshots[self.elapsed] = self.radar.snapshot(sid, market.exchange, now=self.now())
        self.after()
        if self.elapsed >= self.end:
            raise asyncio.CancelledError
        self.elapsed += seconds

    async def run_until(self, end, notify=None):
        self.end = end
        with self.assertRaises(asyncio.CancelledError):
            await self.radar.run(lambda: self.active, notify or (lambda: self.alerts.append(self.elapsed)))

    async def test_one_catalog_call_for_every_pair_each_five_seconds_and_no_depth(self):
        catalog = tuple(f"A{i}/EUR" for i in range(1200)) + ("BTC/EUR", "ETH/BTC")
        for exchange in ("okx", "binance"):
            with self.subTest(exchange=exchange):
                self.market.exchange = exchange
                self.market.spot_symbols.return_value = catalog
                self.elapsed = 0
                self.calls.clear()
                self.market.quotes.reset_mock()
                await self.run_until(10)
                self.assertEqual(self.calls, [0, 5, 10])
                self.assertEqual(self.market.quotes.await_count, 3)
                for call in self.market.quotes.await_args_list:
                    self.assertEqual(call.args[0], catalog)
                    self.assertEqual(call.kwargs, {"require_catalog": True})
                self.market.depth.assert_not_awaited()
                snap = self.snapshots[10]
                self.assertEqual(set(snap.quotes), set(catalog))
                self.assertEqual(snap.metrics()["fresh"], 1202)
                self.assertFalse(snap.priority)
                self.assertIn("1202/1202", snap.telegram())
                self.assertIn("наблюдение, не сигнал на покупку", snap.telegram())
                self.assertLessEqual(len(snap.telegram()), 620)

    async def test_real_elapsed_horizons_previous_ask_to_current_bid_with_costs_and_one_alert(self):
        def change(q):
            bid = 99.99 if self.elapsed < 60 else 101 if self.elapsed < 300 else 102
            return replace(q, bid=bid, ask=bid + 0.01)
        self.change = change
        await self.run_until(310)
        self.assertFalse(self.snapshots[55].changes[60])
        self.assertFalse(self.snapshots[295].changes[300])
        self.assertAlmostEqual(self.snapshots[60].changes[60][_BTC], 101 * 0.998 / (100 * 1.002) - 1)
        snap = self.snapshots[300]
        self.assertAlmostEqual(snap.changes[300][_BTC], 102 * 0.998 / (100 * 1.002) - 1)
        self.assertAlmostEqual(snap.changes[60][_BTC], 102 * 0.998 / (101.01 * 1.002) - 1)
        self.assertEqual(snap.priority, (_BTC,))
        self.assertEqual(self.alerts, [60, 300])
        self.assertIn("BTC/USDT", snap.telegram())
        self.assertIn("1 мин", snap.telegram())
        self.assertIn("5 мин", snap.telegram())
        self.assertLessEqual(len(snap.telegram()), 620)

    async def test_costs_suppress_gross_rise_and_new_crossings_are_coalesced(self):
        self.market.spot_symbols.return_value = (_BTC, "SOL/USDT", "ETH/USD")
        starts = {_BTC: 60, "SOL/USDT": 65, "ETH/USD": 70}

        def change(q):
            bid = 101 if self.elapsed >= starts[q.symbol] else 100.2 if self.elapsed >= 55 else 99.99
            return replace(q, bid=bid, ask=bid + 0.01)
        self.change = change

        def broken_notify():
            self.alerts.append(self.elapsed)
            raise RuntimeError("must not stop the worker")

        await self.run_until(90, broken_notify)
        self.assertEqual(self.alerts, [60, 75])
        self.assertEqual(self.snapshots[60].priority, (_BTC,))
        self.assertLess(self.snapshots[60].changes[60]["SOL/USDT"], 0)
        self.assertEqual(len(self.snapshots[90].priority), 3)
        self.assertEqual(self.calls[-1], 90)

    async def test_rejects_stale_future_mismatched_and_malformed_books_and_duplicate_source_times(self):
        tweaks = [
            {"bid": float("nan")}, {"ask": float("inf")}, {"ask_size": 0}, {"bid_size": -1},
            {"ask_size": True}, {"bid": 101}, {"exchange": "binance"}, {"symbol": _BTC},
            {"source_at": _START - 6}, {"source_at": _START + 1}, {"observed_at": _START + 1},
            {"observed_at": _START - 6}, {"source_at": float("nan")}, {"source_at": _START},
        ]
        self.market.spot_symbols.return_value = tuple(f"A{i}/USD" for i in range(len(tweaks))) + (_BTC,)
        def invalidate(q):
            if q.symbol == _BTC:
                return q
            changes = tweaks[int(q.symbol[1:-4])]
            return replace(q, **{k: self.now() + 1 if v == _START + 1 else v for k, v in changes.items()})

        self.change = invalidate
        await self.run_until(5)
        self.assertEqual(set(self.snapshots[0].quotes), {_BTC, "A13/USD"})
        self.assertEqual(set(self.snapshots[5].quotes), {_BTC})

    async def test_gaps_and_old_slices_never_trigger_recheck(self):
        self.change = lambda q: (replace(q, bid_size=0) if self.elapsed == 30 else
                                 replace(q, bid=103, ask=104) if self.elapsed >= 60 else q)
        await self.run_until(85)
        self.assertFalse(self.snapshots[60].changes[60])
        self.assertFalse(self.alerts)

    async def test_missing_one_pair_resets_only_its_history_and_rejects_early_or_late_baselines(self):
        self.market.spot_symbols.return_value = (_BTC, "GAP/USD", "LATE/USD", "EARLY/USD")

        def change(q):
            if q.symbol == "GAP/USD" and self.elapsed == 30:
                return replace(q, ask_size=0)
            if q.symbol == "LATE/USD" and self.elapsed <= 5:
                return replace(q, source_at=self.now() - (5 if self.elapsed == 0 else 0.5))
            if q.symbol == "EARLY/USD" and self.elapsed == 60:
                return replace(q, source_at=self.now() - 0.01)
            if q.symbol == _BTC:
                return replace(q, source_at=None)
            return q

        self.change = change
        await self.run_until(95)
        self.assertEqual(set(self.snapshots[60].changes[60]), {_BTC})
        self.assertEqual(set(self.snapshots[65].changes[60]), {_BTC, "LATE/USD", "EARLY/USD"})
        self.assertNotIn("GAP/USD", self.snapshots[90].changes[60])
        self.assertIn("GAP/USD", self.snapshots[95].changes[60])
        self.assertEqual(self.snapshots[95].metrics()["exchange_clocks"], 3)

    async def test_ambiguous_catalog_or_duplicate_rows_never_supply_history(self):
        self.market.spot_symbols.return_value = (_BTC, _BTC)
        await self.run_until(0)
        self.market.quotes.assert_not_awaited()
        self.assertEqual(self.snapshots[0].errors, 1)

        class RepeatedRows(dict):
            def items(self):
                yield from super().items()
                yield _BTC, self[_BTC]

        self.market.spot_symbols.return_value = (_BTC, "ETH/USD")
        self.market.quotes.side_effect = lambda *args, **kwargs: RepeatedRows(self.quotes(*args, **kwargs))
        await self.run_until(0)
        self.assertEqual(set(self.snapshots[0].quotes), {"ETH/USD"})

    async def test_cancellation_during_io_propagates_and_clears_session(self):
        entered = asyncio.Event()
        blocked = asyncio.Event()

        async def stall(*args, **kwargs):
            entered.set()
            await blocked.wait()

        self.market.quotes.side_effect = stall
        task = asyncio.create_task(self.radar.run(lambda: self.active, lambda: self.fail("unexpected recheck")))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.market.quotes.assert_awaited_once()
        self.assertFalse(self.radar.snapshot(1, "okx", now=self.now()).quotes)

    async def test_bounded_history_and_no_repeated_alert_on_sustained_growth(self):
        def change(q):
            return replace(q, bid=100 + self.elapsed / 10, ask=100.01 + self.elapsed / 10)

        def check_bound():
            self.assertLessEqual(len(self.radar._history[_BTC]), 63)

        self.change = change
        self.after = check_bound
        await self.run_until(700)
        self.assertEqual(self.alerts, [60])
        self.assertEqual(self.snapshots[700].priority, (_BTC,))
        self.assertIn(_BTC, self.snapshots[700].changes[300])

    async def test_snapshot_expires_and_is_scoped_to_session_and_venue(self):
        self.change = lambda q: replace(q, bid=103, ask=104) if self.elapsed >= 60 else q

        def check():
            if self.elapsed != 60:
                return
            for sid, venue, timestamp in ((2, "okx", self.now()), (1, "binance", self.now()),
                                          (1, "okx", self.now() + 5.01), (1, "okx", self.now() - 0.01)):
                snap = self.radar.snapshot(sid, venue, now=timestamp)
                self.assertFalse(snap.quotes)
                self.assertFalse(snap.priority)
                self.assertFalse(snap.changes[60])
                self.assertNotIn(_BTC, snap.telegram())
            self.assertIn(_BTC, self.radar.snapshot(1, "okx", now=self.now()).quotes)

        self.after = check
        await self.run_until(60)
        self.assertEqual(self.alerts, [60])
        self.assertFalse(self.radar.snapshot(1, "okx", now=self.now()).quotes)

    async def test_timeout_backoff_recovery_and_unsupported_ccxt(self):
        def load(symbols, *, require_catalog):
            if self.elapsed < 30:
                self.calls.append(self.elapsed)
                raise TimeoutError if not self.elapsed else MarketError("private text must not be displayed")
            return self.quotes(symbols, require_catalog=require_catalog)

        self.market.quotes.side_effect = load
        await self.run_until(35)
        self.assertEqual(self.calls, [0, 10, 30, 35])
        self.assertNotIn("private text", self.snapshots[10].telegram())
        self.assertEqual(self.snapshots[35].metrics()["errors"], 2)
        self.assertIn(_BTC, self.snapshots[35].quotes)
        ccxt = Mock(spec=CcxtMarket, exchange="kraken")
        ccxt.spot_symbols = AsyncMock(return_value=(_BTC,))
        ccxt.radar_quotes = AsyncMock(side_effect=BatchQuotesUnavailable("private text"))
        self.active = (2, ccxt)
        await self.run_until(40)
        self.assertIn("не поддерживает", self.snapshots[40].telegram())
        self.assertNotIn("private text", self.snapshots[40].telegram())
        ccxt.quotes.assert_not_awaited()
        ccxt.radar_quotes.assert_awaited_once_with()

    async def test_switch_mid_request_discards_old_response_and_idle_worker_stops_fetching(self):
        def switch(symbols, *, require_catalog):
            result = self.quotes(symbols, require_catalog=require_catalog)
            if self.elapsed == 60 and self.active[0] == 1:
                self.active = (2, self.market)
                return {_BTC: replace(result[_BTC], bid=103, ask=104)}
            return result

        self.market.quotes.side_effect = switch

        def stop():
            if self.elapsed >= 65:
                self.active = None
        self.after = stop
        await self.run_until(80)
        self.assertFalse(self.alerts)
        self.assertIn(_BTC, self.snapshots[65].quotes)
        self.assertFalse(self.snapshots[65].changes[60])
        self.assertLessEqual(max(self.calls), 65)
        self.assertFalse(self.radar.snapshot(2, "okx", now=self.now()).quotes)

    def test_fee_rate_is_bounded(self):
        for rate in (-0.001, float("nan"), float("inf"), 1, True):
            with self.assertRaises(ValueError):
                MarketRadar(rate)
