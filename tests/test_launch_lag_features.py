"""Regressions for decisions using the trailing day only."""

import math
import unittest

import numpy as np

from research_launch_lag_features import FRICTION, Selection, masks, scan

NAMES = tuple(sorted(["BTC-USDT"] + [f"{chr(65 + i)}-USDT" for i in range(12)]))
BTC = NAMES.index("BTC-USDT")


def data():
    x = np.full((576, len(NAMES), 6), 2500.0)
    h = np.tile(np.sin(np.arange(91) * 1.357)[:, None] * 0.001, (1, len(NAMES)))
    move = np.full(len(NAMES), 0.005)
    fast = np.full(len(NAMES), 0.002)
    move[BTC] = 0.02
    fast[BTC] = 0.001
    fast[0] = -0.001
    move[0] = 0.002
    move[-1] = 0.03
    z = np.vstack(
        [
            np.zeros((1, len(NAMES))),
            h,
            (move - fast) / 3,
            (move - fast) / 3,
            (move - fast) / 3,
            fast,
        ]
    )
    x[:288, :, :4] = np.exp(np.cumsum(z, axis=0)).repeat(3, axis=0)[:, :, None]
    x[288:, :, :4] = x[287, :, :4]
    return x


def first(x, engine=None, t=0):
    return next(scan(t, x, engine or Selection(NAMES)))


class TestLag(unittest.TestCase):
    def test_strict_separation_and_ties(self):
        stamp, rows = first(data())
        self.assertEqual(stamp["liquid"], 12)
        self.assertEqual(stamp["wide"], 1)
        self.assertEqual(
            [(z["kind"], z["symbol"]) for z in rows],
            [
                ("lag", "B-USDT"),
                ("lag", "C-USDT"),
                ("simple", "A-USDT"),
                ("simple", "B-USDT"),
                ("leader", "L-USDT"),
                ("leader", "B-USDT"),
            ],
        )
        r = rows[0]
        self.assertAlmostEqual(r["beta"], 1)
        self.assertAlmostEqual(r["noise"], 0)
        self.assertAlmostEqual(r["score"], 0.015 - FRICTION)
        self.assertEqual(r["hour"], 30000)
        self.assertEqual(r["quartile"], 30000)

    def test_exact_costs_and_positive_trend(self):
        self.assertAlmostEqual(math.exp(FRICTION), 1.0015 / 0.9985 / 0.998**2)
        x = data()
        x[276:, BTC, 3] = x[275, BTC, 3] * 1.003
        cut, rows = first(x)
        self.assertTrue(cut["wide"])
        self.assertFalse(rows)
        x = data()
        x[276:, 4:, 3] = x[275, 4:, 3] * 0.98
        cut, rows = first(x)
        self.assertFalse(cut["wide"])
        self.assertEqual(rows, [])

    def test_missing_and_stale(self):
        x = data()
        x[0, 0] = np.nan
        x[287, 1, 5] = 0
        x[10, 3, 3] = np.nan
        a = masks(x)
        self.assertEqual(a.shape, (288, len(NAMES)))
        self.assertFalse(a[0, 0] or a[0, 1] or a[0, 3])
        self.assertTrue(a[1, 0])
        cut, rows = first(x)
        self.assertFalse(rows)
        self.assertEqual(cut["liquid"], 9)
        self.assertFalse(cut["wide"])
        x = data()
        x[20, BTC] = np.nan
        cut, rows = first(x)
        self.assertFalse(cut["btc_ok"])
        self.assertFalse(rows)

    def test_exact_volume_boundaries(self):
        x = data()
        x[:288, 0, 5] = 500
        x[0, 0, 5] += 342000
        x[287, 0, 5] += 14000
        # Both the previous day and the last hour meet the respective limit.
        self.assertTrue(masks(x)[0, 0])
        x[0, 0, 5] -= 0.01
        self.assertFalse(masks(x)[0, 0])
        x[0, 0, 5] += 100000
        x[287, 0, 5] -= 0.01
        self.assertFalse(masks(x)[0, 0])
        x = data()
        x[:72, 1, 5] = 0
        x[60, 1, 5] = 1000
        self.assertTrue(masks(x)[0, 1])
        x[60, 1, 5] = 999.99999
        self.assertFalse(masks(x)[0, 1])

    def test_no_future_or_nonpositive_factor_variance(self):
        x = data()
        cut, rows = first(x)
        x[288:] = np.nan
        self.assertEqual(first(x), (cut, rows))
        x[:276, BTC, 3] = x[275, BTC, 3]
        self.assertEqual(first(x)[1], [])

    def test_time_cut_and_separate_clocks(self):
        e = Selection(NAMES)
        x = data()
        c1, a = first(x, e, 0)
        c2, b = first(x, e, 11)
        c3, c = first(x, e, 12)
        self.assertEqual([z["symbol"] for z in a], [z["symbol"] for z in c])
        self.assertFalse(
            {(z["kind"], z["symbol"]) for z in a}
            & {(z["kind"], z["symbol"]) for z in b}
        )
        self.assertEqual(c1["lag"], c2["lag"])
        self.assertEqual(c2["lag"], c3["lag"])
        later = Selection(NAMES)
        self.assertTrue(later.choose(264, 264, x[:288], masks(x)[0])[1])
        self.assertFalse(later.choose(265, 265, x[:288], masks(x)[0])[1])
        with self.assertRaises(ValueError):
            later.choose(266, 266, x[:289], masks(x)[0])

    def test_capped_beta_negative_beta_and_empty_history(self):
        x = data()
        x[:276, 1, 3] = x[:276, BTC, 3] ** 3
        x[276:, 1, 3] = x[276:, 1, 3] / x[275, BTC, 3] * x[275, 1, 3]
        x[285:, 1, 3] *= 1.003
        x[:276, 0, 3] = 1 / x[:276, BTC, 3]
        x[276:, 0, 3] = x[276:, 0, 3] / x[275, BTC, 3] * x[275, 0, 3]
        cut, rows = first(x)
        self.assertEqual(rows[0]["beta"], 2)
        self.assertTrue(all(y["symbol"] != NAMES[0] for y in rows))
        x[:288] = np.nan
        cut, rows = first(x)
        self.assertEqual(cut["liquid"], 0)
        self.assertFalse(rows)
