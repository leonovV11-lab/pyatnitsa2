"""Only released fund flow dates and executable spot observations may enter decisions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_breadth_data import HOUR
from research_experts_data import DAY
from research_flows_data import (
    NAMES,
    Flow,
    Stamp,
    aligned,
    candles,
    load_spot,
)
from research_joint_data import TEST


class FlowData(unittest.TestCase):
    def setUp(self):
        self.t = TEST + np.arange(-30, 7, dtype=np.int64) * DAY
        self.a = np.full((37, 2), np.nan)
        self.a[:27, :] = 1
        self.a[6, 0] = -1
        self.a[7, 1] = -2
        self.a[27:] = 1000

    def test_lag_and_ties(self):
        v = Flow(self.t, self.a)
        result, dates = aligned(v, TEST, 0)
        np.testing.assert_allclose(result, [1.0, 17 / 21])
        self.assertEqual(list(dates), [TEST - 4 * DAY] * 2)
        other, _ = aligned(v, TEST, 7)
        np.testing.assert_allclose(other, [0.9, 17 / 21])
        with self.assertRaises(ValueError):
            aligned(v, TEST, -1)
        with self.assertRaises(ValueError):
            aligned(v, TEST + HOUR, 0)
        self.assertFalse(v.x.flags.writeable)
        self.assertFalse(v.days.flags.writeable)

    def test_age_missing_and_bad_values(self):
        self.a[15:, 1] = np.nan
        result, _ = aligned(Flow(self.t.copy(), self.a.copy()), TEST, 0)
        self.assertTrue(np.isnan(result[1]))
        self.a[:22, 1] = 0
        self.assertEqual(
            aligned(Flow(self.t.copy(), self.a.copy()), TEST, 0)[0][1], 0.0
        )
        self.a[0, 0] = np.inf
        with self.assertRaises(ValueError):
            Flow(self.t, self.a)
        with self.assertRaises(ValueError):
            Flow(self.t[::-1], np.zeros_like(self.a))

    def test_trade_marks_not_fabricated_in_zero_volume_hour(self):
        a = np.tile([100.0, 102.0, 99.0, 101.0, 1000.0], (24 * 119, len(NAMES), 1))
        a[1, 0] = np.nan
        a[47, 1] = np.nan
        a[48:72, 2] = np.nan
        x = candles(a)
        self.assertTrue(np.isnan(x[0, 0, 0]))
        self.assertEqual(x[0, 0, 5], 101.0)
        self.assertEqual(x[0, 0, 6], 23000.0)
        self.assertTrue(np.isnan(x[1, 1, 7]))
        self.assertEqual(x[1, 1, 8], 101.0)
        self.assertTrue(np.isnan(x[2, 2]).all())
        v = Stamp("bitstamp", TEST, NAMES, x)
        self.assertEqual(v.days, 7)
        with self.assertRaises(ValueError):
            Stamp("binance", TEST, NAMES, x)
        b = a.copy()
        b[0, 0, 1] = 90
        with self.assertRaises(ValueError):
            candles(b)
        with self.assertRaises(ValueError):
            candles(a[:-1])
        with self.assertRaises(ValueError):
            candles(a.astype(np.float32))

    def test_load_rejects_new_bytes(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "bitstamp.npz").write_bytes(b"bad")
            (root / "bitstamp.json").write_bytes(b'{"sha":"unrelated"}')
            with self.assertRaises(ValueError):
                load_spot(root)
