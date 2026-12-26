import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from live_execution_ledger import ExecutionLedger
from live_position_ops import PositionOperations
from live_pressure_watch import MODEL, PressureWatch
from live_session import SessionJournal
from news_live import LiveJournal


class SessionWatch(unittest.IsolatedAsyncioTestCase):
    async def test_digest_is_scoped_time_checked_and_separate_from_cash(self):
        now = 1800000000
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "watch.db")
            sessions = SessionJournal(journal.connect)
            ops = PositionOperations(
                ExecutionLedger(journal.connect),
                sessions,
                "one",
                {},
                {},
                journal.setup_current,
            )
            initial = await ops.command("/watch")
            assert initial
            self.assertIn("сесси", initial.text)
            for i, text in enumerate(
                ("/start", "OKX, 500 USDT, 12ч", "Нет активов", "Начать"), 1
            ):
                sessions.handle("one", i, text, as_of=now)
            active = sessions.active("one", as_of=now)
            assert active
            rows = [
                {
                    "event_id": asset,
                    "source": "chart",
                    "revision": "test",
                    "session_id": i,
                    "symbol": asset + "/USDT",
                    "decision": "observe_unknown",
                }
                for i, asset in ((active.id, "ETH"), (active.id + 1, "NEVER"))
            ]
            journal.market_evidence.record_entry_observations(
                "okx", rows, as_of=now + 1
            )
            PressureWatch(journal.connect)
            with closing(journal.connect()) as db, db:
                db.execute(
                    "INSERT INTO pressure_watch VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        MODEL,
                        "okx",
                        "BTC/USDT",
                        now,
                        now + 10,
                        100.0,
                        1,
                        2,
                        0.02,
                        1,
                        0.01,
                        now + 21601,
                    ),
                )
            with patch("live_position_ops.time.time", return_value=now + 100):
                early = await ops.command("/watch")
            assert early
            self.assertIn("ETH/USDT", early.text)
            self.assertNotIn("NEVER", early.text)
            self.assertIn("завершено 0", early.text)
            self.assertNotIn("покупай", early.text.lower())
            with patch("live_position_ops.time.time", return_value=now + 21602):
                later = await ops.command("/watch")
            assert later
            self.assertIn("завершено 1", later.text)
            self.assertIn("+1.00%", later.text)
            self.assertEqual(journal.telegram.counts(), {})
