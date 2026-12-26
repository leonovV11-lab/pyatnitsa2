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

    def bulletin(self) -> str:
        text = self.radar.notice(8, "binance")
        if text is None:
            self.fail("Expected a fresh, approved radar bulletin")
        return text

    def test_observations_require_opt_in_current_session_and_fresh_prices(self):
        self.update()
        self.assertIsNone(self.radar.notice(8, "binance"))
        self.radar.follow(8, "binance", True)
        self.assertIsNone(self.radar.notice(9, "binance"))
        self.assertIsNone(self.radar.notice(8, "okx"))
        msg = self.bulletin()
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

    async def test_second_crossing_survives_cooldown_without_a_third_event(self):
        self.radar.follow(8, "binance", True)
        signal = Mock()
        signal.wait = AsyncMock()
        names = ("BTC/USDT", "ETH/USDT")
        started = self.now
        steps = iter(("first", "second", "timer", "done"))

        async def wait():
            step = next(steps)
            if step == "first":
                self.update(names=names[:1])
            elif step == "second":
                self.now = started + 15
                self.update(names=names)
            elif step == "timer":
                self.now = started + 60
                self.update(names=names)
                raise TimeoutError
            else:
                raise asyncio.CancelledError

        signal.wait.side_effect = wait
        with (patch("live_reply_worker._send_confirmed", new=AsyncMock(return_value=("sent", 1))) as send,
              patch("live_reply_worker.asyncio.timeout", wraps=asyncio.timeout) as timer,
              patch("live_reply_worker._log"), self.assertRaises(asyncio.CancelledError)):
            await run_radar_notices(AsyncMock(), 101, self.radar, lambda: (8, self.market), signal)
        self.assertEqual([call.args[0] for call in timer.call_args_list], [None, None, 45, None])
        self.assertEqual(send.await_count, 2)
        self.assertIn("ETH/USDT", send.await_args_list[-1].args[2])
        self.assertNotIn("BTC/USDT", send.await_args_list[-1].args[2])

    def test_expired_or_reversed_moves_are_not_replayed_with_a_later_crossing(self):
        self.radar.follow(8, "binance", True)
        self.update()
        self.assertIn("BTC/USDT", self.bulletin())
        self.now += 15
        self.update(names=("BTC/USDT", "ETH/USDT"))
        self.assertIsNone(self.radar.notice(8, "binance"))
        self.now += 45
        self.assertIsNone(self.radar.notice(8, "binance"))  # no fresh book
        self.update(names=("BTC/USDT",))  # ETH no longer qualifies
        self.assertIsNone(self.radar.notice(8, "binance"))
        for _ in range(48):
            self.now += 5
            self.update()
        self.update(names=("BTC/USDT", "SOL/USDT"))
        text = self.bulletin()
        self.assertIn("SOL/USDT", text)
        self.assertNotIn("BTC/USDT", text)
        self.assertNotIn("ETH/USDT", text)

    def test_one_digest_holds_five_strongest_and_expires_even_if_prices_refresh(self):
        self.radar.follow(8, "binance", True)
        names = tuple(f"ASSET{i}/USD" for i in range(1000))
        self.update(names=names)
        self.assertEqual(len(self.radar._bulletins), 5)
        self.assertEqual(self.bulletin().count("/USD"), 5)
        self.now += 5
        self.update(names=("ETH/USD",))
        self.radar.defer(120)
        for _ in range(24):
            self.now += 5
            self.update(names=("ETH/USD",))
        self.assertIsNone(self.radar.notice(8, "binance"))
        self.assertIsNone(self.radar.notice_delay())

    async def test_unsubscribe_and_resubscribe_during_send_ignores_the_old_failure(self):
        self.radar.follow(8, "binance", True)
        self.update()
        event = Mock()
        event.wait = AsyncMock(side_effect=[True, asyncio.CancelledError])

        async def reject(*_args):
            self.radar.follow(8, "binance", False)
            self.radar.follow(8, "binance", True)
            return "rejected", 1

        with (patch("live_reply_worker._send_confirmed", side_effect=reject),
              patch("live_reply_worker._log"), self.assertRaises(asyncio.CancelledError)):
            await run_radar_notices(AsyncMock(), 101, self.radar, lambda: (8, self.market), event)
        self.assertTrue(self.radar.following(8, "binance"))

    async def test_new_opt_in_during_inflight_poll_survives_discarding_old_response(self):
        active = (8, self.market)
        next_market = Mock(spec=Market, exchange="okx")
        subscribed = []

        async def poll(market):
            nonlocal active
            if market is self.market:
                active = (9, next_market)
                self.radar.follow(9, "okx", True)
            return RadarSnapshot(), {}

        async def stop(_delay):
            subscribed.append(self.radar.following(9, "okx"))
            raise asyncio.CancelledError

        with (patch.object(self.radar, "_poll", side_effect=poll), patch.object(self.radar, "_sleep", stop),
              self.assertRaises(asyncio.CancelledError)):
            await self.radar.run(lambda: active, Mock())
        self.assertEqual(subscribed, [True])

    async def test_late_rejection_cannot_cancel_new_venue_subscription(self):
        self.radar.follow(8, "binance", True)
        self.update()
        event = Mock()
        event.wait = AsyncMock(side_effect=[True, asyncio.CancelledError])

        async def reject(*_args):
            self.radar._reset((9, Mock(spec=Market, exchange="okx")))
            self.radar.follow(9, "okx", True)
            return "rejected", 1

        with (patch("live_reply_worker._send_confirmed", side_effect=reject),
              patch("live_reply_worker._log"), self.assertRaises(asyncio.CancelledError)):
            await run_radar_notices(AsyncMock(), 101, self.radar, lambda: (8, self.market), event)
        self.assertTrue(self.radar.following(9, "okx"))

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
