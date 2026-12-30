"""Coverage, execution and alignment for omitted OKX symbols."""

import unittest

import numpy as np

from research_launch_adaptive_universe import merge, scan, vintage


class CheckUniverse(unittest.TestCase):
    def test_never_backfill_first_price_or_trade_a_flat_mark(self):
        a = np.full((6, 7), np.nan)
        a[1] = [9.0, 12.0, 8.0, 11.0, 5.0, 55.0, 1.0]
        a[4] = [10.0, 12.0, 8.0, 10.0, 3.0, 30.0, 1.0]
        b = vintage(a)
        self.assertTrue(np.isnan(b[0]).all())
        self.assertTrue(np.isnan(a[2]).all())
        np.testing.assert_array_equal(b[1], a[1])
        np.testing.assert_array_equal(b[2], [11.0, 11.0, 11.0, 11.0, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(b[5], [10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0])
        a[2, 2] = 33
        self.assertRaises(ValueError, vintage, a)

    def test_registration_sorting_expiry_and_duplication(self):
        a = np.full((5, 1, 7), 9.0)
        extra = {"SD": np.full((4, 7), 6.0)}
        names, arr = merge(("TRX",), a, extra, 1)
        self.assertEqual(names, ("SD", "TRX"))
        self.assertTrue(np.all(arr[:3, 0] == 6.0))
        self.assertTrue(np.isnan(arr[3:, 0]).all())
        self.assertTrue(np.all(arr[:, 1] == 9.0))
        self.assertRaises(ValueError, merge, ("SD",), a, extra, 1)
        self.assertRaises(ValueError, merge, ("BTC",), a, extra, -1)

    def test_empty_ticks_no_turnover_or_eligibility(self):
        x = np.full((2200, 7), np.nan)
        row = scan(x, 2100, 2196, 6, 588)
        self.assertEqual(row["strict"], 0)
        self.assertEqual(row["volume"], 0)
        self.assertEqual(row["carry"], 0)
        x[:] = [4.0, 4.0, 4.0, 4.0, 1000.0, 4000.0, 1.0]
        x[1900] = np.nan
        row = scan(x, 2100, 2196, 6, 588)
        self.assertEqual(row["strict"], 0)
        self.assertEqual(row["volume"], 16)
        self.assertEqual(row["carry"], 16)
        x[2100:, 5] = 0.0
        self.assertRaises(ValueError, scan, x, 2, 10, 6, 588)
        self.assertRaises(ValueError, scan, x, 2100, 2196, 4, 588)
