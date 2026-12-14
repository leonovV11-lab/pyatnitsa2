import time
import unittest
from dataclasses import replace
from decimal import Decimal

from live_checked_plan import checked_plan
from market import InstrumentRules, MarketError, OrderBook


def limits(step="0.01", quantity_step="0.1", min_notional=None):
    return InstrumentRules(
        "okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT",
        Decimal(step), Decimal(quantity_step), Decimal(quantity_step), None,
        min_notional=Decimal(min_notional) if min_notional is not None else None,
    )


def book(bids=(("99.90", "0.25"), ("99.70", "2")), asks=(("100", "0.3"), ("100.10", "2"))):
    now = time.time()
    return OrderBook(
        "BTC/USDT", "okx", tuple((Decimal(price), Decimal(quantity)) for price, quantity in bids),
        tuple((Decimal(price), Decimal(quantity)) for price, quantity in asks), now, now,
    )


def card(**updates):
    return {"entry_min": "99.00", "entry_max": "100.10", "stop": "98.009", "tp1": "104.009", "tp2": "108.009",
            "fee_rate": "0.001", "extra_cost_per_side": "0.001", **updates}


class LiveCheckedPlanTests(unittest.TestCase):
    def test_uses_rounded_levels_and_worst_liquidation_price_at_exact_lot_size(self):
        result = checked_plan(limits(), book(), card(), spendable=Decimal("100.3002"), risk=Decimal(10))
        self.assertEqual((result.price, result.quantity), (Decimal("100.10"), Decimal(1)))
        self.assertEqual((result.stop, result.tp1, result.tp2),
                         (Decimal("98.00"), Decimal("104.00"), Decimal("108.00")))
        self.assertEqual((result.average_price, result.worst_bid, result.worst_ask),
                         (Decimal("100.07"), Decimal("99.70"), Decimal("100.10")))
        self.assertEqual(result.tp1_quantity + result.tp2_quantity, result.quantity)
        self.assertEqual(result.notional_with_cost, Decimal("100.3002"))
        self.assertGreater(result.stressed_loss, Decimal("100.3002") - Decimal(98) * Decimal("0.998"))
        self.assertLessEqual(result.stressed_loss, Decimal(10))
        self.assertGreater(result.stressed_ratio, Decimal(1))

    def test_rounding_can_destroy_the_after_cost_reward_even_with_current_price_in_range(self):
        weak = card(entry_max="100", stop="99.05", tp1="101.75", tp2="101.85")
        with self.assertRaisesRegex(MarketError, "payoff"):
            checked_plan(limits(step="1"), book(bids=(("100", "2"),)), weak,
                         spendable=Decimal(200), risk=Decimal(20))

    def test_partial_exit_moves_toward_feasible_lots_when_half_misses_minimum(self):
        rules = limits(min_notional="30")
        plan = card(entry_max="100", stop="75", tp1="101", tp2="250")
        market = book(asks=(("100", "0.5"), ("100.10", "2")))
        result = checked_plan(rules, market, plan, spendable=Decimal("50.1"), risk=Decimal(30))
        self.assertEqual((result.tp1_quantity, result.tp2_quantity), (Decimal("0.3"), Decimal("0.2")))
        self.assertGreaterEqual(result.tp1 * result.tp1_quantity, Decimal(30))
        self.assertGreaterEqual(result.tp2 * result.tp2_quantity, Decimal(30))

    def test_confirmation_must_hold_at_current_bid_before_sizing(self):
        with self.assertRaisesRegex(MarketError, "Уровень подтверждения"):
            checked_plan(limits(), book(), card(confirmation_level="99.90"),
                         spendable=Decimal(200), risk=Decimal(20))
        result = checked_plan(limits(), book(), card(confirmation_level="99.80"),
                              spendable=Decimal(200), risk=Decimal(20))
        self.assertGreater(result.quantity, 0)

    def test_wide_current_spread_blocks_a_previously_valid_card(self):
        with self.assertRaisesRegex(MarketError, "spread"):
            checked_plan(limits(), book(bids=(("99.50", "2"),)), card(),
                         spendable=Decimal(200), risk=Decimal(20))

    def test_slippage_guard_sizes_only_from_acceptable_levels_on_both_sides(self):
        guarded = book(bids=(("99.90", "0.4"), ("99.55", "10")), asks=(("100", "0.2"), ("100.40", "10")))
        result = checked_plan(limits(), guarded, card(entry_max="100.50"), spendable=Decimal(200), risk=Decimal(20))
        self.assertEqual((result.quantity, result.worst_bid, result.worst_ask),
                         (Decimal("0.2"), Decimal("99.90"), Decimal(100)))
        thin = book(bids=(("99.90", "0.1"), ("99.55", "10")))
        with self.assertRaisesRegex(MarketError, "partial"):
            checked_plan(limits(), thin, card(), spendable=Decimal(200), risk=Decimal(20))

    def test_stale_or_mismatched_depth_cannot_size_a_card(self):
        for snapshot in (
            replace(book(), observed_at=time.time() - 10),
            replace(book(), venue="binance"),
            replace(book(), symbol="ETH/USDT"),
        ):
            with self.subTest(snapshot=snapshot), self.assertRaises(MarketError):
                checked_plan(limits(), snapshot, card(), spendable=Decimal(200), risk=Decimal(20))
