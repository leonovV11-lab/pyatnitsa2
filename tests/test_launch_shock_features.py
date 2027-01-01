"""Synthetic pressure events and confirmation-clock boundaries."""

import unittest

import numpy as np

from research_launch_lag_features import masks
from research_launch_shock_features import Selection, scan

NAMES = (
    "AA-USDT",
    "BB-USDT",
    "BTC-USDT",
    "CC-USDT",
    "DD-USDT",
    "EE-USDT",
    "FF-USDT",
    "GG-USDT",
    "HH-USDT",
    "II-USDT",
)


def data():
    x = np.ones((576, len(NAMES), 6))
    x[:, :, 4:] = 3000.0
    # AA: both, BB: only turnover, BTC: only rebound, CC: neither.
    for j in range(4):
        move = 0.05 + 0.01 * j
        x[276:288, j, :4] = 1 - move
        if j in (0, 1):
            x[276:288, j, 5] = 6000
        if j in (0, 2):
            x[286, j, 2] = 1 - move - 0.01
            x[287, j, 3] = x[287, j, 1] = 1 - move + 0.001
        x[276:288, j, 4] = x[276:288, j, 5] / (1 - move)
    return x


def first(x, engine=None, t=0):
    return next(scan(t, x, engine or Selection(NAMES)))


class TestPressure(unittest.TestCase):
    def test_surge_and_reversal_are_different(self):
        cut, rows = first(data())
        self.assertEqual(cut["liquid"], 10)
        self.assertEqual(cut["universe"], "ff03")
        self.assertEqual(
            [(r["kind"], r["symbol"]) for r in rows],
            [
                ("shock", "AA-USDT"),
                ("flow", "BB-USDT"),
                ("flow", "AA-USDT"),
                ("bounce", "BTC-USDT"),
                ("bounce", "AA-USDT"),
                ("plain", "CC-USDT"),
                ("plain", "BTC-USDT"),
            ],
        )
        r = rows[0]
        self.assertEqual((r["surge"], r["rebound"]), (1, 1))
        self.assertAlmostEqual(r["vwap"], 0.95)
        self.assertEqual(r["volume"], 36000)
        self.assertEqual(r["hour"], 72000)
        self.assertAlmostEqual(r["market"], 0.0)
        self.assertAlmostEqual(r["gap"], -np.log(0.951))
        self.assertEqual(r["noise"], 0.0)

    def test_three_candle_confirmation(self):
        x = data()
        x[286, 0, 2] = 0.95
        self.assertFalse(first(x)[0]["shock"])
        x[284, 0, 2] = 0.11
        self.assertFalse(first(x)[0]["shock"])
        x[285, 0, 2] = 0.949
        x[285, 0, 1] = 0.952
        self.assertTrue(first(x)[0]["shock"])
        x[285:288, 0, 4] = 6000 / 0.952
        self.assertFalse(first(x)[0]["shock"])

    def test_past_only_and_not_a_broad_fall(self):
        x = data()
        q = first(x)
        x[288:] = np.nan
        self.assertEqual(first(x), q)
        x[276:288, 4:, :4] = 0.93
        cut, rows = first(x)
        self.assertFalse(rows)
        self.assertTrue(cut["wide"])
        x[200, 1] = np.nan
        self.assertFalse(first(x)[0]["wide"])

    def test_exclude_noisy_tokens(self):
        x = data()
        x[11:276:24, 0, 3] = 1.06
        self.assertEqual(first(x)[0]["shock"], 0)

    def test_pause_and_hour_boundary(self):
        e = Selection(NAMES)
        x = data()
        self.assertEqual(first(x, e, 0)[0]["shock"], 1)
        self.assertEqual(first(x, e, 23)[0]["shock"], 0)
        self.assertEqual(first(x, e, 24)[0]["shock"], 1)
        self.assertTrue(e.choose(252, 252, x[:288], masks(x)[0])[1])
        self.assertFalse(Selection(NAMES).choose(253, 253, x[:288], masks(x)[0])[1])
        with self.assertRaises(ValueError):
            e.choose(270, 270, x[:289], masks(x)[0])
