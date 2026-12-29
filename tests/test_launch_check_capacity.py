"""Artificial candles only for the scalar participation and turnover checks."""

import unittest

import numpy as np

from research_launch_check_capacity import attempt, flow

BUY = 1.0015 * 1.002
SELL = 0.9985 * 0.998
EMPTY = {"entry_cap": 0.0, "entry_price": 0.0, "due": 0, "net": 0.0, "unfilled": 0.0}


def grid(n=300):
    return np.tile(
        np.array([100.0, 100.0, 100.0, 100.0, 100.0, 10000.0, 10, 70.0, 7000.0]), (n, 1)
    )


def execution(x, i, base, price, close=None):
    mark = price if close is None else close
    x[i] = [
        price,
        max(price, mark),
        min(price, mark),
        mark,
        base,
        base * price,
        10 if base else 0,
        0,
        0,
    ]


class AttemptTests(unittest.TestCase):
    def test_first_close_is_the_gate_even_if_next_vwap_is_outside(self):
        for change, allowed in (
            (0.005, True),
            (-0.005, True),
            (0.005 + 5e-15, True),
            (-0.005 - 5e-15, True),
            (0.005 + 2e-14, False),
            (-0.005 - 2e-14, False),
        ):
            x = grid()
            execution(x, 0, 100, 108, 100 * (1 + change))
            execution(x, 1, 2, 101, 100)
            out = attempt(x, 100, 100, daily=True)
            if not allowed:
                self.assertEqual(out, EMPTY)
            else:
                self.assertEqual(out["entry_price"], 101)
                self.assertEqual(out["entry_cap"], 0.02)
                self.assertEqual(out["due"], 290)
                self.assertAlmostEqual(
                    out["net"], 0.02 * (100 * SELL - 101 * BUY) / 100, places=14
                )
                self.assertEqual(out["unfilled"], 0.0)

    def test_untradeable_first_or_execution_bar_cancels_entry(self):
        for bar in (0, 1):
            for col in (0, 3, 4, 5, 6):
                for value in (0.0, -1.0, np.nan, np.inf):
                    x = grid()
                    x[bar, col] = value
                    self.assertEqual(attempt(x, 100, 100, daily=True), EMPTY)

    def test_continuous_cap_and_six_exit_pieces(self):
        x = grid()
        execution(x, 1, 24, 100, 97.5)
        # The intermediate bar and seventh possible opening are out of bounds.
        execution(x, 2, 100, 500)
        execution(x, 9, 100, 500)
        for k in range(6):
            execution(x, 3 + k, 2 + k, 101 + k)
        x.setflags(write=False)
        out = attempt(x, 100, 100, daily=True)
        self.assertEqual(out["due"], 3)
        self.assertEqual(out["entry_cap"], 0.24)
        # Five fills take 0.20 units, only 0.04 of 0.07 remains in the sixth.
        proceeds = sum((i + 2) * (101 + i) / 100 for i in range(5)) + 0.04 * 106
        self.assertAlmostEqual(
            out["net"], (proceeds * SELL - 24 * BUY) / 100, places=14
        )
        self.assertEqual(out["unfilled"], 0.0)

    def test_partial_exit_remainder_is_lost_and_refund_is_not_income(self):
        x = grid()
        execution(x, 1, 20, 100, 97.5)
        for k in range(3, 9):
            execution(x, k, 0, 100)
        execution(x, 3, 2, 90)
        execution(x, 5, 50, 100)
        x[5, 0] = np.nan
        execution(x, 8, 3, 110)
        out = attempt(x, 100, 80, daily=True)
        self.assertAlmostEqual(out["unfilled"], 0.15, places=14)
        self.assertAlmostEqual(
            out["net"], ((1.8 + 3.3) * SELL - 20 * BUY) / 80, places=14
        )

    def test_all_missing_sales_cost_full_reserve_only_if_fully_bought(self):
        x = grid()
        x[1, 3] = 96
        x[3:9] = np.nan
        for budget in (40.0, 125.0):
            out = attempt(x, 100, budget, daily=True)
            size = min(1, budget / (100 * BUY))
            self.assertAlmostEqual(out["unfilled"], size)
            self.assertAlmostEqual(out["net"], -size * 100 * BUY / budget)

    def test_vwap_stop_not_first_close_or_gross_spend(self):
        x = grid()
        execution(x, 1, 100, 102, 100)
        x[2, 3] = 102 * (0.975 + 2e-14)
        x[3, 3] = 102 * (0.975 + 5e-15)
        self.assertEqual(attempt(x, 100, 100, daily=True)["due"], 5)

    def test_gap_precedes_recovery_and_illiquid_exits_are_skipped(self):
        x = grid()
        x[4, 3] = np.nan
        x[6] = np.nan
        execution(x, 7, 100, 111)
        out = attempt(x, 100, 70, daily=True)
        self.assertEqual(out["due"], 6)
        self.assertAlmostEqual(out["net"], 111 * SELL / (100 * BUY) - 1)

    def test_trailing_is_daily_only_and_uses_running_high(self):
        x = grid(1977)
        x[1, 3] = 103.0
        x[2, 3] = 104.0
        x[3, 3] = 104.0 * 0.9875
        self.assertEqual(attempt(x[:300], 100, 50, daily=True)["due"], 5)
        self.assertEqual(attempt(x, 100, 50)["due"], 1969)

    def test_all_weekday_cutoffs_and_daily_last_close(self):
        for tick in range(0, 1153, 288):
            n = 1968 - tick + 9
            x = grid(n)
            due = 1968 - tick + 1
            x[due - 1, 3] = 10
            execution(x, due, 100, 120)
            out = attempt(x, 100, 90)
            self.assertEqual(out["due"], due)
            self.assertAlmostEqual(out["net"], 120 * SELL / (100 * BUY) - 1)
        x = grid()
        x[289, 3] = 0
        self.assertEqual(attempt(x, 100, 80, daily=True)["due"], 290)

    def test_invalid_clock_and_dimensions(self):
        for x in [grid(299), grid(301), grid(300)[:, :8]]:
            with self.assertRaises(ValueError):
                attempt(x, 100, 50, daily=True)
        with self.assertRaises(ValueError):
            attempt(grid(300), 100, 50)


class FlowTests(unittest.TestCase):
    def test_concentration_uses_quote_median_includes_idle_bars(self):
        hour = np.stack([grid(12), grid(12)], axis=1)
        hour[:, 1, 5] = [0, 0, 0, 0, 0, 1, 3, 4, 4, 6, 8, 10]
        hour[:, 1, 6] = [0, 0, 0, 0, 0, 1, 30, 1, 40, 1, 10, 1]
        hour.setflags(write=False)
        expected = ((1 + 9 + 16 + 16 + 36 + 64 + 100) / 36**2, 10 / 36, 7 / 12, 2 / 3)
        np.testing.assert_allclose(flow(hour, 1), expected, atol=1e-15, rtol=0)
        np.testing.assert_allclose(
            flow(hour, 0), (1 / 12, 1 / 12, 1, 1), atol=1e-15, rtol=0
        )

    def test_invalid_hour_or_symbol(self):
        hour = grid(12)[:, None, :]
        for a, j in ((hour[:-1], 0), (hour, -1), (hour, 1)):
            with self.assertRaises(ValueError):
                flow(a, j)
        hour[:, 0, 5] = 0
        with self.assertRaises(ValueError):
            flow(hour, 0)
