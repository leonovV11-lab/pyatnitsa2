import tempfile
import unittest
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_spot_hedge import HOUR, RESERVE, charge, combined, cover, target_units
from research_spot_portfolio import DAY, FILL_DELAY, Tape, Terms, midnight
from research_spot_replication import events, minute_tape

FIRST = midnight("2026-01-05")


def contract(n):
    rows = np.full((n*24, 11), 10000.0)
    rows[:, 0] = FIRST + np.arange(len(rows))*HOUR
    return rows


class HedgeTests(unittest.TestCase):
    def test_equal_fall_hedge_with_separate_cash_and_close_cost(self):
        bars = contract(2)
        bars[12:, 1:] = 9000
        ledger = cover(FIRST, bars, {}, np.array([200, 0]), False)
        orders = ledger["orders"]
        self.assertEqual(len(orders), 2)
        self.assertEqual(orders[0]["time"], FIRST+FILL_DELAY+HOUR)
        self.assertEqual(orders[0]["after"], .02)
        self.assertEqual(orders[1]["time"], FIRST+DAY+FILL_DELAY+HOUR)
        self.assertEqual(orders[1]["after"], 0)
        costs = charge(D(".02"), D(10000), False) + charge(D("-.02"), D(9000), False)
        self.assertAlmostEqual(ledger["daily"][1]["nav"], float(RESERVE+20-costs))
        self.assertAlmostEqual(ledger["daily"][0]["nav"], ledger["daily"][1]["nav"])

    def test_payments_before_short_are_discarded_and_missing_mark_uses_hour_open(self):
        rates = {FIRST+HOUR: (.04, 10000), FIRST+11*HOUR: (.01, None), FIRST+19*HOUR: (-.001, 11000)}
        result = cover(FIRST, contract(1), rates, np.array([100]), False)
        self.assertEqual((result["payments"], result["proxy"]), (2, 1))
        self.assertAlmostEqual(result["daily"][0]["funding"], .89)
        empty = cover(FIRST, contract(1), rates, np.array([0]), False)
        self.assertEqual(empty["daily"][0]["nav"], 500)
        self.assertEqual(empty["orders"], [])

    def test_short_respects_notional_minimum_cap_and_reduction_delay(self):
        self.assertEqual(target_units(D(550), RESERVE, D(10000), D(0)), D(".025"))
        self.assertEqual(target_units(D(49), RESERVE, D(10000), D(0)), D(0))
        self.assertEqual(target_units(D(0), RESERVE, D(10000), D(".025")), D(0))
        bars = contract(1)
        bars[14, 8] = 17000
        out = cover(FIRST, bars, {}, np.array([500]), True)
        self.assertEqual(out["orders"][0]["time"], FIRST+FILL_DELAY+4*HOUR)
        self.assertEqual(out["guards"], 1)
        self.assertEqual(out["orders"][1]["time"], FIRST+15*HOUR)
        bars[14, 8] = 30000
        with self.assertRaises(ValueError):
            cover(FIRST, bars, {}, np.array([500]), True)

    def test_portfolio_uses_whole_budget_and_idle_hedge(self):
        spot = {"daily": [550]*7+[480]*7}
        flat = cover(FIRST, contract(14), {}, np.zeros(14), False)
        outcome = combined(spot, flat)
        np.testing.assert_allclose(outcome["weekly_nav"], [1000, 1050, 980])
        self.assertAlmostEqual(outcome["pct"][0], 5)
        self.assertEqual(outcome["hits"], 0)
        self.assertEqual(outcome, combined(spot, None, float(RESERVE)))

    def test_threshold_uses_equity_not_rounded_logarithm_and_keeps_quiet_weeks(self):
        outcome = combined({"daily": [1100]*7+[1209.9999]*7+[1209.9999]*7}, None)
        self.assertEqual((outcome["hits"], outcome["weeks"]), (1, 3))
        for data in ([1000]*7, [1100]*15, [1100]*13+[0], [1000]*13+[float("nan")]):
            with self.assertRaises(ValueError):
                combined({"daily": data}, None)
        with self.assertRaises(ValueError):
            combined({"daily": [1000]*14}, {"daily": [{"nav": 100}]})

    def test_empty_minute_waits_for_an_actual_trade_without_filling_gaps(self):
        stamp = FIRST+DAY+FILL_DELAY
        terms = Terms(*map(D, (".01", ".01", ".01", "100", "5")))
        tape = Tape(FIRST, ("BTCUSDT",), (terms,), np.full((8, 7, 1), 100.))
        ledger = {"trades": [{"symbol": "BTCUSDT", "entry": stamp, "open": 100., "kind": "mark"}]}
        points = events(ledger)
        self.assertEqual(points, {("BTCUSDT", stamp): 100.})
        rows = np.array([[stamp, 90, 90, 90, 90, 0, 0], [stamp+60, 100, 100, 100, 100, 2, 200],
                         [stamp+300, 112, 112, 112, 112, 2, 224]], dtype=float)
        with tempfile.TemporaryDirectory() as folder:
            name = Path(folder)/"events.npz"
            np.savez(name, BTCUSDT=rows)
            self.assertEqual(minute_tape(tape, name, points, 0).bars[-1, 1, 0], 100.)
            self.assertEqual(minute_tape(tape, name, points, 5).bars[-1, 1, 0], 112.)
            with self.assertRaises(ValueError):
                minute_tape(tape, name, points, 15)
            np.savez(name, BTCUSDT=rows[[0, 2]])
            with self.assertRaises(ValueError):
                minute_tape(tape, name, points, 0)
