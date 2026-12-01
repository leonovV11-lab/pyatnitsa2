import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from live_trade_notices import TradeNotices


class TradeNoticeTests(unittest.TestCase):
    def test_duplicate_event_and_ambiguous_send_survive_restart(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            def connect():
                db = sqlite3.connect(path)
                db.row_factory = sqlite3.Row
                return db

            pool = TradeNotices(connect)
            self.assertTrue(pool.enqueue("route", "stop:S1", {"text": "Стоп"}, as_of=10))
            self.assertFalse(pool.enqueue("route", "stop:S1", {"text": "Повтор"}, as_of=11))
            notice = pool.claim("route", as_of=11)
            assert notice is not None
            self.assertEqual(notice.payload, {"text": "Стоп"})
            self.assertTrue(pool.mark_sending("route", notice, as_of=11))
            reopened = TradeNotices(connect)
            self.assertIsNone(reopened.claim("route", as_of=61))
            self.assertEqual(reopened.health("route"), {"unconfirmed": 1})

    def test_restart_before_external_send_can_retry(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"

            def connect():
                return sqlite3.connect(path)

            pool = TradeNotices(connect)
            pool.enqueue("route", "session:1:end", {"session_id": 1}, as_of=10)
            first = pool.claim("route", as_of=11)
            assert first is not None
            restarted = TradeNotices(connect)
            resumed = restarted.claim("route", as_of=61)
            assert resumed is not None
            self.assertFalse(pool.mark_sending("route", first, as_of=61))
            self.assertTrue(restarted.mark_sending("route", resumed, as_of=61))

    def test_explicit_rate_limit_reschedules(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            def connect():
                db = sqlite3.connect(path)
                db.row_factory = sqlite3.Row
                return db

            queue = TradeNotices(connect)
            queue.enqueue("route", "event", {"text": "Открыта"}, as_of=10)
            notice = queue.claim("route", as_of=10)
            assert notice is not None
            queue.complete("route", notice, "rate_limited", as_of=10, delay=3)
            self.assertIsNone(queue.claim("route", as_of=12))
            repeated = queue.claim("route", as_of=13)
            assert repeated is not None
            queue.complete("route", repeated, "sent", as_of=13)
            self.assertEqual(queue.health("route"), {"sent": 1})
