"""Causal slots, first-day prices, turnover caps and complete Monday weeks."""

import unittest
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
from test_research_events_data import START, listing

from research_events_cash import replay
from research_events_data import HOUR, WEEK, spec


def change(value, clock=6, symbol="AAA", shift=0):
    a = listing(symbol, shift)
    x = a.x.copy()
    x[clock, :7] = [value, value, value, value, 2000000 / value, 2000000, 1200000]
    return replace(a, x=x)


class CashTest(unittest.TestCase):
    def test_impossible_fee_budget_does_not_reserve_slot(self):
        for case in ("base", "stress"):
            trades = [listing("AAA", quote=10000), change(120, symbol="BBB", shift=1)]
            ledger = replay(trades, spec(), case, START, 1)
            self.assertEqual([x["symbol"] for x in ledger["trades"]], ["BBB"])
            self.assertEqual(ledger["summary"]["skipped"], 1)

    def test_exact_goal_on_full_budget_and_empty_weeks(self):
        r = replay([change(110)], replace(spec(), seats=2), "raw", START, 3)
        self.assertEqual(r["summary"]["hits"], 1)
        self.assertEqual(r["summary"]["idle"], 2)
        self.assertEqual(r["summary"]["gap"], 2)
        self.assertEqual(r["summary"]["end"], 1050.0)
        self.assertEqual(len(r["daily"]), 21)
        self.assertEqual(r["weeks"][1]["start_nav"], 1050.0)
        self.assertEqual(r["weeks"][-1]["start"], START + 2 * WEEK)
        self.assertAlmostEqual(r["trades"][0]["debit"], 500.0)
        b = replay([change(110)], replace(spec(), seats=2), "base", START, 1)
        self.assertLess(b["weeks"][0]["ratio"], 0.05)
        self.assertFalse(b["weeks"][0]["hit"])

    def test_busy_slot_released_only_after_sale(self):
        # Decision 2, buy 3, sell 6. A second signal at 6 cannot spend a still-open position.
        assets = [change(110), change(130, symbol="BBB", shift=4), change(120, symbol="CCC", shift=5)]
        r = replay(assets, spec(), "raw", START, 1)
        self.assertEqual([t["symbol"] for t in r["trades"]], ["AAA", "CCC"])
        self.assertEqual(r["summary"]["skipped"], 1)
        self.assertEqual(r["summary"]["end"], 1320.0)
        self.assertEqual(r["trades"][1]["debit"], 1100.0)

    def test_debit_cannot_exceed_known_turnover_limit(self):
        a = listing(quote=120000.0)
        r = replay([a], spec(), "base", START, 1)
        self.assertLessEqual(r["trades"][0]["debit"], 120)
        self.assertLess(r["summary"]["end"], 1000)
        self.assertEqual(replay([a], spec(), "base", START, 1, initial=D(9))["summary"]["trades"], 0)
        for initial in (D(0), D("NaN"), D(-1)):
            with self.assertRaises(ValueError):
                replay([a], spec(), "base", START, 1, initial=initial)

    def test_missing_sale_and_entry_do_not_reuse_cash(self):
        a = listing()
        x = a.x.copy()
        x[6:9] = np.nan
        r = replay([replace(a, x=x), change(120, symbol="BBB", shift=10)], spec(), "raw", START, 1)
        self.assertEqual(r["summary"]["end"], 0.0)
        self.assertEqual(r["summary"]["lost"], 1)
        self.assertEqual(len(r["trades"]), 1)
        x = a.x.copy()
        x[3] = np.nan
        r = replay([replace(a, x=x)], spec(), "base", START, 1)
        self.assertEqual(r["summary"]["end"], 1000.0)
        self.assertEqual(r["summary"]["missed"], 1)

    def test_grace_and_delayed_sale(self):
        a = change(120, clock=8)
        x = a.x.copy()
        x[6:8] = np.nan
        a = replace(a, x=x)
        r = replay([a], spec(), "raw", START, 1)
        self.assertEqual(r["trades"][0]["exit"], START + 8 * HOUR)
        r = replay([a], spec(), "stress", START, 1)
        self.assertEqual(r["trades"][0]["entry"], START + 5 * HOUR)
        self.assertEqual(r["trades"][0]["exit"], START + 8 * HOUR)

    def test_mark_to_market_and_three_minute_observations(self):
        a = change(150, clock=23)
        b = change(112, clock=27)
        x = a.x.copy()
        x[27] = b.x[27]
        x[:, 7:] = np.column_stack([np.ones(42), np.ones(42), x[:, 0], x[:, 0], x[:, 0]])
        a = replace(a, x=x)
        for minute in [None, 0, 1, 5]:
            r = replay([a], replace(spec(), hold=24), "raw", START, 1, minute=minute)
            self.assertEqual(r["daily"][0], 1500.0)
            self.assertEqual(r["daily"][1], 1120.0)
            self.assertEqual(r["trades"][0]["entry"], START + 3 * HOUR + (minute or 0) * 60)
        with self.assertRaises(ValueError):
            replay([a], spec(), "raw", START, 1, minute=2)
        with self.assertRaises(ValueError):
            replay([a], spec(), "unknown", START, 1)

    def test_no_prices_after_end_can_create_positions(self):
        latest = listing(shift=158)
        result = replay([latest], spec(), "base", START, 1)
        self.assertEqual(result["summary"]["trades"], 0)
