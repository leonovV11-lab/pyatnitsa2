import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from live_execution_ledger import ExecutionLedger, Fill
from live_execution_quality import execution_detail_lines
from live_trade_notices import TradeNotices
from news_live import LiveJournal


class ExecutionQualityTests(unittest.TestCase):
    def test_only_confirmed_exit_delivery_matches_later_sales(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "journal.sqlite")
            ledger = ExecutionLedger(journal.connect)
            notices = TradeNotices(journal.connect)
            with closing(ledger.connect()) as db, db:
                db.execute("INSERT INTO signal_positions VALUES ('owner','card',7,'okx','BTC/USDT','account',NULL)")
                db.execute("""
                    INSERT INTO telegram_deliveries(signal_id,route,state,next_attempt_at,sent_at)
                    VALUES('card','owner','sent',100,100)
                """)
            payload = {"exit_signal": "card", "exit_reference_bid": "105", "exit_level": "tp1"}
            notices.enqueue("owner", "exit-one", payload, as_of=115)
            notice = notices.claim("owner", as_of=115)
            assert notice is not None
            self.assertTrue(notices.mark_sending("owner", notice, as_of=118))
            notices.complete("owner", notice, "sent", as_of=120)
            fills = [
                Fill("1", "1", "buy", Decimal(1), Decimal(100), Decimal(0), "USDT", 105),
                Fill("2", "2", "sell", Decimal("0.5"), Decimal(106), Decimal(0), "USDT", 119),
                Fill("3", "3", "sell", Decimal("0.5"), Decimal(104), Decimal(0), "USDT", 129),
            ]
            with (
                closing(ledger.connect()) as db,
                patch.object(ledger, "records", return_value=[fill.record("BTC/USDT") for fill in fills]),
            ):
                before = execution_detail_lines(ledger, "owner", db=db, session_id=7, as_of=125)
                after = execution_detail_lines(ledger, "owner", db=db, session_id=7, as_of=135)
                self.assertEqual(len(before), 1)
                self.assertIn("p90 5.0 с", before[0])
                self.assertIn("p90 9.0 с", after[1])
                self.assertIn("-0.95%", after[2])
