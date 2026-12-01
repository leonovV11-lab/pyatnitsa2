import sqlite3
import tempfile
import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from live_execution_ledger import (
    ExecutionLedger,
    Fill,
    OrderState,
    PositionError,
    VerifiedAccount,
)
from live_fx import FxLeg, HistoricalRate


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

    def test_order_boundary_and_pending_reconciliation_survive_restart_even_after_zero(self):
        self.ledger.bind(
            "owner", "signal", 1, "okx", "BTC/USDT", "test-account", "buy",
            [fill(2, 1, "buy", "1", "10", 120)], start=110,
            order_state=OrderState("1", "buy", Decimal(1), False, 125, Decimal(1), 115, Decimal(10)),
        )
        self.bind("sell", [fill(3, 3, "sell", "1", "11", 130)])
        self.ledger = ExecutionLedger(self.connect)
        order, = [link for link in self.ledger.linked_orders("owner", pending_only=True) if link.order == "1"]
        self.assertEqual((order.start, order.latest_fill_at, order.remaining), (110, 120, Decimal(1)))
        self.assertEqual((order.latest_fill_id, order.recorded_quantity), ("2", Decimal(1)))
        self.assertEqual(order.limit_price, Decimal(10))
        self.assertEqual(self.ledger.open_positions("owner"), [])
        # The terminal state can arrive before its last fill, so keep this in the reconciliation queue.
        terminal = OrderState("1", "buy", Decimal(0), True, 150, Decimal(2), 115)
        self.ledger.refresh(order, [], terminal)
        order, = [link for link in self.ledger.linked_orders("owner", pending_only=True) if link.order == "1"]
        self.assertFalse(order.reconciled)
        position = self.ledger.refresh(
            order, [fill(1, 1, "buy", "0.5", "9", 105), fill(4, 1, "buy", "1", "10", 145)], terminal,
        )
        self.assertEqual(position.quantity, Decimal(1))
        updated, = [link for link in self.ledger.linked_orders("owner", "signal") if link.order == "1"]
        self.assertTrue(updated.reconciled)
        self.assertEqual((updated.latest_fill_id, updated.recorded_quantity), ("4", Decimal(2)))

    def test_known_order_started_before_delivery_cannot_be_linked(self):
        with self.assertRaises(PositionError):
            self.ledger.bind(
                "owner", "signal", 1, "okx", "BTC/USDT", "test-account", "buy",
                [fill(2, 1, "buy", "1", "10", 120)], start=110,
                order_state=OrderState("1", "buy", Decimal(0), True, 125, Decimal(1), 105),
            )
        self.assertIsNone(self.ledger.get("owner", "signal"))

    def test_migration_follows_proven_uid_and_never_claims_an_unverified_credential(self):
        self.bind("buy", [fill(1, 1, "buy", "1", "10", 100)])
        stable = "uid:" + "d" * 64
        identity = VerifiedAccount("okx", "other-credential", stable)
        self.assertEqual(self.ledger.verify_account(identity), stable)
        self.assertEqual(self.ledger.get("owner", "signal").account, "test-account")
        identity = VerifiedAccount("okx", "test-account", stable)
        self.assertEqual(self.ledger.verify_account(identity), stable)
        position = self.ledger.get("owner", "signal")
        self.assertEqual(position.account, stable)
        self.assertEqual(self.ledger.unlinked_orders("okx", "BTC/USDT", stable, ("1", "2")), {"2"})
        self.assertEqual(self.ledger.linked_orders("owner", "signal")[0].account, stable)
        with self.assertRaises(PositionError):
            self.ledger.verify_account(VerifiedAccount("okx", "test-account", "uid:" + "e" * 64))

    def test_fee_valuation_persists_with_fill_time_and_restores_as_of_fifo(self):
        self.bind("buy", [Fill("1", "1", "buy", Decimal(2), Decimal(100), Decimal("-0.02"), "BNB", 122)])
        position = self.bind("sell", [fill(2, 2, "sell", "1", "110", 185)])
        first = self.ledger.valuation("owner", position)
        self.assertIsNone(first.realized)
        fee, = first.missing_fees
        self.assertEqual((fee.fill_id, fee.asset, fee.currency, fee.stamp), ("1", "BNB", "USDT", 122))
        leg = FxLeg("BNB/USDT", "BNB-USDT", False)
        with self.assertRaises(PositionError):
            self.ledger.set_fee_rate(
                "owner", position, "1", HistoricalRate("okx", "BNB", "USDT", Decimal(300), 180, (leg,)),
            )
        conversion = HistoricalRate("okx", "BNB", "USDT", Decimal(300), 120, (leg,))
        self.ledger.set_fee_rate("owner", position, "1", conversion)
        self.ledger.set_fee_rate("owner", position, "1", conversion)
        self.ledger = ExecutionLedger(self.connect)
        current = self.ledger.valuation("owner", position)
        self.assertEqual((current.open_cost, current.realized, current.missing_fees), (Decimal(103), Decimal("6.9"), ()))
        self.assertEqual([(flow.stamp, flow.value) for flow in current.flows], [(185, Decimal("6.9"))])
        cutoff = self.ledger.valuation("owner", position, end=180)
        self.assertEqual((cutoff.open_cost, cutoff.realized, cutoff.flows), (Decimal(206), Decimal(0), ()))

    def test_order_and_callback_rollback_atomically(self):
        self.bind("buy", [fill(1, 1, "buy", "1", "10", 100)])
        with closing(self.connect()) as db, db:
            db.execute("CREATE TABLE notices(signal TEXT)")

        def enqueue_then_fail(db, position):
            self.assertEqual(position.closed_at, 120)
            db.execute("INSERT INTO notices VALUES(?)", (position.signal,))
            raise PositionError("rollback")

        with self.assertRaisesRegex(PositionError, "rollback"):
            self.ledger.bind(
                "owner", "signal", 1, "okx", "BTC/USDT", "test-account", "sell",
                [fill(2, 2, "sell", "1", "12", 120)], on_change=enqueue_then_fail,
            )
        self.assertEqual(self.ledger.get("owner", "signal").quantity, Decimal(1))
        self.assertEqual(self.ledger.orders("owner", "signal"), [("1", "buy")])
        with closing(self.connect()) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM notices").fetchone()[0], 0)

    def test_canonical_unicode_pair_can_bind_and_value_native_fees(self):
        symbol = "币安人生/USDC"
        position = self.bind("buy", [
            Fill("1", "2", "buy", Decimal(2), Decimal(10), Decimal("-0.1"), "币安人生", 120),
        ], venue="binance", symbol=symbol)
        self.assertEqual(position.quantity, Decimal("1.9"))
        self.assertEqual(self.ledger.valuation("owner", position).open_cost, Decimal(20))
