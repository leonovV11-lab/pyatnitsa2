import sqlite3
import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from live_execution_ledger import ExecutionLedger, Fill, OrderState
from live_session import SessionJournal
from live_sqlite_backup import copy_live_database
from live_trade_notices import TradeNotices

_NOW = 1_700_000_000
_ROUTE = "owner-fixture"


def state(path: Path):
    def connect():
        db = sqlite3.connect(path)
        db.row_factory = sqlite3.Row
        return db

    return SessionJournal(connect), ExecutionLedger(connect), TradeNotices(connect)


class LiveSqliteBackupTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.directory / "working news-live.sqlite3"
        self.backup = self.directory / "backup.sqlite3"
        self.restored = self.directory / "restored.sqlite3"

    def test_online_backup_and_isolated_restore_keep_sessions_fills_and_delivery_states(self):
        with closing(sqlite3.connect(self.source)) as writer:
            writer.execute("PRAGMA journal_mode=WAL")
            writer.execute("CREATE TABLE snapshot_probe(value TEXT)")
            writer.commit()
            sessions, ledger, notices = state(self.source)
            for update, command in enumerate(("/start", "Binance, 100 USDT, 30м", "BTC 0.5", "Начать"), 1):
                sessions.handle(_ROUTE, update, command, as_of=_NOW)
            session = sessions.active(_ROUTE, as_of=_NOW)
            assert session is not None
            fill = Fill("3", "2", "buy", Decimal(1), Decimal(20), Decimal("-0.1"), "USDT", _NOW + 1)
            order = OrderState("2", "buy", Decimal(1), False, _NOW + 5, Decimal(1), _NOW + 1, Decimal(20))
            position = ledger.bind(
                _ROUTE, "signal", session.id, "binance", "SOL/USDT", "account-fixture", "buy", [fill],
                start=_NOW, order_state=order,
            )
            notices.enqueue(_ROUTE, "sent", {"text": "known sent"}, as_of=_NOW)
            sent = notices.claim(_ROUTE, as_of=_NOW)
            assert sent is not None
            notices.complete(_ROUTE, sent, "sent", as_of=_NOW)
            notices.enqueue(_ROUTE, "in-flight", {"text": "delivery unknown"}, as_of=_NOW + 1)
            in_flight = notices.claim(_ROUTE, as_of=_NOW + 1)
            assert in_flight is not None
            self.assertTrue(notices.mark_sending(_ROUTE, in_flight, as_of=_NOW + 1))
            notices.enqueue(_ROUTE, "pending", {"text": "still due"}, as_of=_NOW + 2)
            writer.execute("INSERT INTO snapshot_probe VALUES('uncommitted')")
            copy_live_database(self.source, self.backup)
            writer.rollback()

        copy_live_database(self.backup, self.restored)
        restored_sessions, restored_ledger, restored_notices = state(self.restored)
        self.assertEqual(restored_sessions.active(_ROUTE, as_of=_NOW + 60), session)
        self.assertEqual(restored_ledger.get(_ROUTE, "signal"), position)
        link, = restored_ledger.linked_orders(_ROUTE, pending_only=True)
        self.assertEqual((link.latest_fill_id, link.remaining, link.limit_price), ("3", Decimal(1), Decimal(20)))
        self.assertEqual(restored_notices.health(_ROUTE), {"pending": 1, "sending": 1, "sent": 1})
        pending = restored_notices.claim(_ROUTE, as_of=_NOW + 60)
        self.assertEqual(pending.identity if pending else None, "pending")
        self.assertEqual(restored_notices.health(_ROUTE), {"prepared": 1, "sent": 1, "unconfirmed": 1})
        self.assertEqual(notices.health(_ROUTE), {"pending": 1, "sending": 1, "sent": 1})
        with closing(sqlite3.connect(self.restored)) as copy:
            self.assertEqual(copy.execute("SELECT COUNT(*) FROM snapshot_probe").fetchone()[0], 0)

    def test_missing_wrong_and_existing_paths_leave_destination_untouched(self):
        with self.assertRaises(FileNotFoundError):
            copy_live_database(self.source, self.backup)
        self.assertFalse(self.source.exists())
        with closing(sqlite3.connect(self.source)) as unrelated:
            unrelated.execute("CREATE TABLE unrelated(value TEXT)")
        with self.assertRaisesRegex(ValueError, "schema"):
            copy_live_database(self.source, self.backup)
        self.assertFalse(self.backup.exists())
        state(self.source)
        self.backup.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            copy_live_database(self.source, self.backup)
        self.assertEqual(self.backup.read_bytes(), b"existing")
