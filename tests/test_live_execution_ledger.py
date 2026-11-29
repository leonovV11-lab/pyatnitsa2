import sqlite3
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from live_execution_ledger import ExecutionLedger, Fill, PositionError


def fill(identity, order, side, quantity, price, stamp):
    return Fill(str(identity), str(order), side, Decimal(quantity), Decimal(price),
                Decimal("-0.1"), "USDT", stamp)


class ExecutionLedgerTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "ledger.sqlite3"
        self.ledger = ExecutionLedger(self.connect)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def bind(self, side, fills, *, venue="okx", symbol="BTC/USDT", signal="signal"):
        return self.ledger.bind("owner", signal, 1, venue, symbol, "test-account", side, fills)

    def test_same_symbol_is_isolated_across_venues_and_partial_sale_survives_restart(self):
        buy = fill(1, 1, "buy", "2", "10", 100)
        self.bind("buy", [buy])
        self.bind("buy", [buy], venue="binance", signal="other")
        partial = fill(2, 2, "sell", "1", "12", 200)
        position = self.bind("sell", [partial])
        self.assertEqual(position.quantity, Decimal(1))
        self.assertEqual(position.realized, Decimal("1.85"))
        self.ledger = ExecutionLedger(self.connect)
        self.assertEqual(self.ledger.get("owner", "signal"), position)
        other = self.ledger.get("owner", "other")
        assert other is not None
        self.assertEqual(other.quantity, Decimal(2))
        closed = self.bind("sell", [fill(3, 3, "sell", "1", "9", 300)])
        self.assertEqual(closed.quantity, 0)
        self.assertEqual(closed.realized, Decimal("0.7"))
        self.assertEqual(closed.closed_at, 300)

    def test_refuses_duplicate_binding_oversell_and_more_than_sixteen_open_positions(self):
        buy = fill(1, 1, "buy", "1", "10", 100)
        self.bind("buy", [buy])
        with self.assertRaises(PositionError):
            self.bind("buy", [buy], signal="unrelated")
        with self.assertRaises(PositionError):
            self.bind("sell", [fill(2, 2, "sell", "2", "12", 200)])
        for index in range(2, 17):
            self.bind("buy", [fill(index, index, "buy", "1", "10", 100)], signal=f"s-{index}")
        with self.assertRaises(PositionError):
            self.bind("buy", [fill(17, 17, "buy", "1", "10", 100)], signal="s-17")
        self.assertEqual(len(self.ledger.open_positions("owner")), 16)
