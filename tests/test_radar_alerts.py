import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from live_market_radar import MarketRadar, RadarSnapshot
from live_reply_worker import run_radar_notices
from market import Market, Quote


class RadarAlerts(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 1800000000.0
        self.radar = MarketRadar(
            0.002, clock=lambda: self.now, monotonic=lambda: self.now
        )
        self.market = Mock(spec=Market, exchange="binance")
        self.radar._reset((8, self.market))

    def update(self, price=100.0, names=("BTC/USDT",), hot=True):
        view = RadarSnapshot(
            catalog=len(names),
            quotes={
                s: Quote(s, "binance", price, price + 0.01, 50, 50, self.now)
                for s in names
            },
            changes={60: {s: 0.011 for s in names}, 300: {}},
            priority=names if hot else (),
        )
        self.radar._publish(view, {}, lambda: None)

    def test_observations_require_opt_in_current_session_and_fresh_prices(self):
        self.update()
        self.assertIsNone(self.radar.notice(8, "binance"))
        self.radar.follow(8, "binance", True)
        self.assertIsNone(self.radar.notice(9, "binance"))
        self.assertIsNone(self.radar.notice(8, "okx"))
        msg = self.radar.notice(8, "binance")
        self.assertIn("BTC/USDT", msg)
        self.assertIn("не сигнал", msg)
        self.assertIsNone(self.radar.notice(8, "binance"))
        self.now += 60
        self.update()
        self.assertIsNone(self.radar.notice(8, "binance"))
        self.update(names=("ETH/USDT",))
        self.now += 6
        self.assertIsNone(self.radar.notice(8, "binance"))
        self.radar._reset((9, self.market))
        self.update()
        self.assertIsNone(self.radar.notice(9, "binance"))

    def test_subsequent_measurement_starts_after_a_minute_and_requires_continuity(self):
        self.update(price=50.0)
        for i in range(1, 73):
            self.now += 5.0
            self.update(price=100.0 if i < 72 else 99.0, hot=False)
        info = self.radar.outcomes
        self.assertEqual((info.completed, info.positive, info.lost), (1, 0, 0))
        self.assertLess(info.total, -0.01)
        self.now += 5
        self.update()
        self.now += 5
        self.update(names=())
        self.assertEqual(info.lost, 1)
        self.assertEqual(info.completed, 1)

    async def test_confirmed_message_uses_only_configured_recipient_and_does_not_retry_unknown(
        self,
    ):
        signal = asyncio.Event()
        signal.set()
        self.update()
        self.radar.follow(8, "binance", True)
        delivered = asyncio.Event()

        async def send(bot, chat_id, body):
            self.assertIs(bot, client)
            self.assertEqual(chat_id, 101)
            self.assertIn("BTC/USDT", body)
            delivered.set()
            return "unconfirmed", 1

        client = AsyncMock()
        with patch(
            "live_reply_worker._send_confirmed", new=AsyncMock(side_effect=send)
        ) as fn:
            task = asyncio.create_task(
                run_radar_notices(
                    client, 101, self.radar, lambda: (8, self.market), signal
                )
            )
            try:
                await asyncio.wait_for(delivered.wait(), timeout=1)
                signal.set()
                await asyncio.sleep(0)
                self.assertEqual(fn.await_count, 1)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.radar.follow(8, "binance", False)
        self.now += 400
        self.update()
        self.assertIsNone(self.radar.notice(8, "binance"))
