import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from live_reply_worker import PollHealth, run_replies
from news_live import LiveMonitor


class LivenessTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_requires_an_actual_completed_poll_and_expires(self):
        state = PollHealth()
        self.assertEqual(state.status(3), "waiting")
        bot = Mock()
        bot.get_webhook_info = AsyncMock(return_value=SimpleNamespace(url=""))
        bot.get_updates = AsyncMock(side_effect=[[], asyncio.CancelledError])
        with (
            patch("live_reply_worker.emit"),
            patch("live_reply_worker.monotonic", return_value=100),
            self.assertRaises(asyncio.CancelledError),
        ):
            await run_replies(bot, 100001, "route", None, asyncio.Event(), health=state)
        self.assertEqual(state.status(101), "ready")
        self.assertEqual(state.status(181), "stale")
        state.stopped = True
        self.assertEqual(state.status(101), "stopped")

    async def test_degraded_session_still_observes_setup_but_never_queues_it(self):
        from live_expectancy import ExecutionExpectancy
        from live_telegram import MARKET_CHART_SOURCE

        now = 1800000017
        session = SimpleNamespace(venue="okx", id=1)
        sessions = Mock()
        sessions.active.return_value = session
        j = Mock()
        j.technical_slots.return_value = 8
        j.has_setup.return_value = False
        sender = SimpleNamespace(route="owner", flush=AsyncMock())
        monitor = LiveMonitor(
            None,
            None,
            j,
            SimpleNamespace(venue="okx", symbols=["BTC/USDT"]),
            publisher=sender,
            technical_fee_rate=0.002,
            sessions=sessions,
        )
        monitor.poll_health = PollHealth()
        event = {
            "id": "one",
            "source": MARKET_CHART_SOURCE,
            "revision": "v1",
            "known_at": now,
        }
        with (
            patch("news_live.emit"),
            patch("news_live.load_fresh_quotes", new=AsyncMock(return_value={})),
            patch.object(
                monitor,
                "price_technical_setup",
                new=AsyncMock(
                    return_value=({"strategy": "v1", "stressed_ratio": 1.2}, "eligible")
                ),
            ),
            patch.object(
                monitor,
                "technical_history",
                return_value={
                    ("BTC/USDT", MARKET_CHART_SOURCE, "v1"): ExecutionExpectancy(
                        40, 40, 30, 0.8, 0.2, "supported"
                    )
                },
            ),
        ):
            count, why = await monitor.publish_technical_setups(
                [(event, "BTC/USDT", {"setup": {}, "market": {}})]
            )
        self.assertEqual(count, 0)
        self.assertIn("Telegram", why)
        j.market_evidence.record_entry_observations.assert_called_once()
        j.issue_setup.assert_not_called()
        sender.flush.assert_not_awaited()
