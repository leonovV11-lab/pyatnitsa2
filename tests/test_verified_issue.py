import time
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from live_expectancy import ExecutionExpectancy
from live_session import SessionJournal
from live_telegram import MARKET_CHART_SOURCE
from news_live import LiveJournal, LiveMonitor


class VerifiedTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ctx = TemporaryDirectory()
        self.addCleanup(ctx.cleanup)
        self.clock = int(time.time())
        self.db = LiveJournal(Path(ctx.name) / "test.db")
        sessions = SessionJournal(self.db.connect)
        for i, text in enumerate(
            ("/start", "OKX, 500 USDT, 1ч", "Нет активов", "Начать"), 1
        ):
            sessions.handle("one", i, text, as_of=self.clock)
        self.session = sessions.active("one", as_of=self.clock)
        self.monitor = LiveMonitor(
            None,
            None,
            self.db,
            SimpleNamespace(venue="okx", symbols=["BTC/USDT"], session_assistant=True),
            publisher=SimpleNamespace(route="one", flush=AsyncMock()),
            sessions=sessions,
            technical_fee_rate=0.002,
        )

    def event(self, i):
        return {
            "id": str(i),
            "source": MARKET_CHART_SOURCE,
            "title": "chart",
            "url": None,
            "published_at": self.clock,
            "known_at": self.clock,
            "revision": "v1",
        }

    def plan(self, t):
        return {
            "quote_observed_at": t,
            "valid_until": t + 300,
            "strategy": "test",
            "stressed_ratio": 1.5,
        }

    def issue(self, i, t=0, symbol="BTC/USDT"):
        at = self.clock + t
        return self.db.issue_setup(
            self.event(i),
            "okx",
            symbol,
            self.plan(at),
            as_of=at,
            telegram_route="one",
            session=self.session,
        )

    def test_overlap_protected_across_scans_and_sources(self):
        card = self.issue(1)
        assert card is not None
        self.assertIsNone(self.issue(2, 1))
        self.assertIsNotNone(self.issue(2, int(card["expires_at"] - self.clock)))

    def test_unclaimed_expired_pending_does_not_await_a_cleanup_pass(self):
        item = self.issue(1)
        assert item
        self.assertEqual(self.db.technical_slots("one", self.clock), 29)
        self.assertEqual(self.db.technical_slots("one", item["expires_at"]), 30)

    def test_rejected_and_skipped_release_capacity_without_unbounded_attempts(self):
        for i in range(60):
            result = self.issue(i)
            self.assertIsNotNone(result)
            assert result is not None
            with closing(self.db.connect()) as conn, conn:
                conn.execute(
                    "UPDATE telegram_deliveries SET state=? WHERE signal_id=?",
                    ("skipped" if i % 2 else "rejected", result["id"]),
                )
            if i == 29:
                self.assertEqual(self.db.technical_slots("one", self.clock), 30)
        self.assertEqual(self.db.technical_slots("one", self.clock), 0)
        self.assertIsNone(self.issue(100))
        self.assertEqual(self.db.technical_slots("one", self.clock + 300), 30)

    async def test_unsupported_is_observed_supported_is_deduplicated(self):
        cand = [
            (self.event(i), "BTC/USDT", {"market": {}, "setup": {}}) for i in range(2)
        ]
        for status, n in (("unknown", 0), ("weak", 0), ("supported", 1)):
            estimate = ExecutionExpectancy(
                100, 100, 50, 0.8, 0.3 if n else -0.1, status
            )
            with (
                patch("news_live.emit"),
                patch.object(
                    self.monitor,
                    "technical_history",
                    return_value={("BTC/USDT", MARKET_CHART_SOURCE, "test"): estimate},
                ),
                patch.object(
                    self.monitor,
                    "price_technical_setup",
                    new=AsyncMock(return_value=(self.plan(self.clock), "eligible")),
                ),
                patch("news_live.load_fresh_quotes", new=AsyncMock(return_value={})),
            ):
                count, reason = await self.monitor.publish_technical_setups(cand)
                self.assertEqual(count, n)
                if not n:
                    self.assertIn("наблюден", reason.lower())
                    assert self.monitor.publisher is not None
                    self.monitor.publisher.flush.assert_not_awaited()
        with closing(self.db.connect()) as conn:
            self.assertEqual(
                conn.execute("SELECT count(*) FROM live_setups").fetchone()[0], 1
            )
            self.assertEqual(
                conn.execute(
                    "SELECT count(*) FROM market_entry_observations"
                ).fetchone()[0],
                2,
            )
