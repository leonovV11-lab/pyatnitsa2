import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pandas as pd

from early_feeds import Context, _book, _flow, _liquidations, _oi, collect_context
from early_monitor import EarlyMonitor, decision, news_context
from early_strategy import HISTORY, STEP, Candle, early_candidate, history_gate
from live_position_ops import deployed_revision
from market import Quote

TIME = 1_800_000_000
PAIR = "ETH/USDT"


def rows():
    btc = [Candle(TIME - i * STEP, 100.4, 99.6, 100, 100_000) for i in range(HISTORY, 0, -1)]
    cand = [*btc[:-1], Candle(TIME - STEP, 100.5, 99.7, 100.4, 400_000)]
    return cand, btc


def sample():
    result = early_candidate(PAIR, *rows(), as_of=TIME)
    assert result is not None
    return result


def context():
    return Context(PAIR, TIME, 0.25, 0.61, 0.001, 10, 0.001, 100.3, 100.4)


class EarlyStrategyTests(unittest.TestCase):
    def test_only_valid_public_commit_ids_are_displayed(self):
        for value, expected in (("c32b" * 10, "c32bc32b"), ("", None), ("invalid-sha", None)):
            with patch.dict("os.environ", {"RAILWAY_GIT_COMMIT_SHA": value}):
                self.assertEqual(deployed_revision(), expected)

    def test_only_closed_aligned_bars_and_no_price_chasing(self):
        cand, btc = rows()
        self.assertAlmostEqual(sample().hourly_change, 0.004)
        for changes in ({"start": TIME}, {"turnover": 15_000}, {"close": 102, "high": 102}):
            modified = [*cand[:-1], replace(cand[-1], **changes)]
            self.assertIsNone(early_candidate(PAIR, modified, btc, as_of=TIME))
        self.assertIsNone(early_candidate(PAIR, cand, btc[1:], as_of=TIME))
        btc[-1] = replace(btc[-1], close=95, low=94)
        self.assertIsNone(early_candidate(PAIR, cand, btc, as_of=TIME))
        with self.assertRaises(ValueError):
            replace(cand[0], turnover=float("nan"))

    def test_history_does_not_consume_future_or_single_day_bursts(self):
        daily = [(TIME - i * 86400, -0.02) for i in range(1, 6) for _ in range(6)]
        self.assertEqual(history_gate(daily + [(TIME, 100)] * 100, as_of=TIME), "suspended")
        self.assertEqual(history_gate(daily[:29], as_of=TIME), "insufficient")
        self.assertEqual(history_gate([daily[0]] * 100, as_of=TIME), "insufficient")
        self.assertEqual(history_gate([(t, -v) for t, v in daily], as_of=TIME), "positive_sample")

    def test_verified_news_risk_and_missing_inputs(self):
        e = {"id": "a", "revision": "r", "source": "sec", "title": "Ethereum fraud",
             "family": "us_crypto_regulation", "published_at": TIME - 20, "known_at": TIME - 5}
        items = [e, e, {**e, "source": "anonymous"}, {**e, "id": "future", "known_at": TIME + 1}]
        news = news_context(PAIR, items, now=TIME)
        self.assertEqual(news, [("a", "r", "us_crypto_regulation", "risk")])
        self.assertEqual(news_context("BTC/USDT", items, now=TIME), [])
        self.assertEqual(decision(sample(), context(), news, "positive_sample", now=TIME, fee=0.001), "news_risk")
        for change, reason in (({}, "shadow_confirmed"), ({"liquidations_usdt": None}, "partial_observation"),
                               ({"imbalance": None}, "incomplete"), ({"oi_change": 0.06}, "leverage_shock"),
                               ({"observed_at": TIME - 1}, "stale"), ({"buy_share": 0.44}, "unconfirmed"),
                               ({"liquidations_usdt": 60_000}, "liquidation_risk")):
            self.assertEqual(decision(sample(), replace(context(), **change), [], "positive_sample",
                                      now=TIME, fee=0.001), reason)


class FeedTests(unittest.IsolatedAsyncioTestCase):
    def test_book_tape_open_interest_liquidation_units(self):
        book = {"ts": TIME * 1000, "bids": [[100, 3]], "asks": [[100.1, 1]]}
        self.assertGreater(_book([book], TIME)[0], 0.49)
        self.assertIsNone(_book([book], TIME + 6)[0])
        trades = [{"instId": "ETH-USDT", "tradeId": str(i), "ts": TIME * 1000, "sz": 1, "px": 100,
                   "side": "buy" if i < 3 else "sell"} for i in range(5)]
        self.assertEqual(_flow(trades, "ETH-USDT", TIME), 0.6)
        self.assertIsNone(_flow(trades + trades, "ETH-USDT", TIME))
        points = [{"symbol": "ETHUSDT", "timestamp": (TIME - k * 300) * 1000, "sumOpenInterest": v}
                  for k, v in enumerate([999999, 105, 100])]
        self.assertAlmostEqual(_oi(points, "ETHUSDT", TIME), 0.05)
        liq = [{"instId": "ETH-USDT-SWAP", "details": [{"sz": 5, "bkPx": 2000, "ts": TIME * 1000}]}]
        contract = [{"instId": "ETH-USDT-SWAP", "ctType": "linear", "ctValCcy": "ETH", "ctVal": 0.1, "ctMult": 1}]
        self.assertEqual(_liquidations(liq, contract, "ETH-USDT", TIME), 1000)
        self.assertIsNone(_liquidations(liq, contract, "ETH-USDT", TIME + 901))

    async def test_exchange_quote_before_signal_cannot_be_a_shadow_entry(self):
        for stamp, expected in ((TIME - 2, "stale"), (TIME, "incomplete")):
            book = [{"ts": stamp * 1000, "bids": [[100.3, 3]], "asks": [[100.4, 1]]}]
            with (patch("early_feeds.time.time", side_effect=[TIME + 0.25, TIME + 0.3]),
                  patch("early_feeds._get", new=AsyncMock(side_effect=[book, None, None, None, None, None]))):
                feed = await collect_context(None, PAIR)
            self.assertEqual(feed.observed_at, stamp)
            self.assertEqual(decision(sample(), feed, [], "positive_sample",
                                      now=TIME + 0.3, fee=0.001), expected)
            with tempfile.TemporaryDirectory() as dirname:
                path = Path(dirname) / "shadow.sqlite"
                def connect():
                    return sqlite3.connect(path)
                monitor = EarlyMonitor(connect)
                monitor.record(sample(), feed, [], now=TIME + 0.3, fee=0.001)
                with closing(connect()) as db:
                    entry, = db.execute("SELECT entry FROM early_observations").fetchone()
                self.assertEqual(entry is None, expected == "stale")

    async def test_unavailable_data_is_not_confirmation(self):
        with patch("early_feeds._get", new=AsyncMock(return_value=None)) as call:
            result = await collect_context(None, PAIR)
            self.assertIsNone(result.oi_change)
            self.assertIsNone(result.liquidations_usdt)
            self.assertIsNone(result.bid)
            self.assertEqual(call.await_count, 6)
            with self.assertRaises(ValueError):
                await collect_context(None, "../ETH/USDT")


class ShadowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.sqlite"
        self.monitor = EarlyMonitor(self.connect)

    def connect(self):
        return sqlite3.connect(self.path)

    def records(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT decision,settled,net FROM early_observations").fetchall()

    async def test_scan_tracks_once_even_after_restart_without_sending(self):
        frames = {}
        for s, series in zip((PAIR, "BTC/USDT"), rows(), strict=True):
            frame = pd.DataFrame([asdict(r) for r in series])
            frame["ts"] = pd.to_datetime(frame.start, unit="s", utc=True)
            frame["volume"] = frame.turnover / frame.close
            frames[s, "15m", 50] = TIME, frame
        with (patch("early_monitor.time.time", return_value=TIME),
              patch("early_monitor.collect_context", new=AsyncMock(return_value=context())) as fetch):
            for monitor in (self.monitor, EarlyMonitor(self.connect)):
                await monitor.scan(None, frames, {PAIR, "BTC/USDT"}, [], fee=0.002)
            fetch.assert_awaited_once()
        self.assertEqual(self.records(), [("learning", None, None)])
        quote = Quote(PAIR, "okx", 100.4, 100.5, 10, 10, TIME + 7200)
        self.monitor.settle({PAIR: quote}, now=TIME + 7199)
        self.assertIsNone(self.records()[0][1])
        self.monitor.settle({PAIR: quote}, now=TIME + 7200)
        self.assertLess(self.records()[0][2], 0)

    def test_missing_exit_is_never_imputed(self):
        self.monitor.record(sample(), context(), [], now=TIME, fee=0.002)
        self.monitor.settle({}, now=TIME + 7400)
        self.assertEqual(self.records(), [("learning", TIME + 7400, None)])
