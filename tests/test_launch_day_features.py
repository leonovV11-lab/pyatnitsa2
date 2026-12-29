"""The universe and predictors must be independent of the following bars."""

import unittest

import numpy as np

from research_launch_day_features import FIELDS, context


def history():
    g = np.zeros((288, 5, 9), float)
    g[..., :4] = 1
    g[..., 4:6] = 10000
    g[..., 6] = 120
    g[..., 7:] = 5500
    return g


NAMES = ("ADAUPUSDT", "BTCUSDT", "ETHUSDT", "JUPUSDT", "USDCUSDT")


class PointInTime(unittest.TestCase):
    def test_eligibility_and_real_asset_suffix(self):
        h = history()
        block = context(0, NAMES, h)
        np.testing.assert_array_equal(block.ids, [1, 2, 3])
        self.assertEqual(block.features.shape, (3, len(FIELDS)))
        self.assertEqual(block.meta["complete"], 5)
        self.assertEqual(block.meta["excluded"], 2)
        self.assertEqual(block.meta["eligible"], 3)
        self.assertTrue(np.isfinite(block.features).all())
        self.assertTrue((block.prices == 1).all())
        self.assertTrue((block.turnover == 120000).all())
        self.assertTrue((block.offers(1000) == 100).all())
        self.assertTrue((block.offers(300) == 30).all())
        self.assertTrue((block.offers(2000) == 120).all())
        self.assertRaises(ValueError, block.offers, float("nan"))

    def test_missing_zero_and_thin(self):
        h = history()
        h[1, 1, :] = np.nan
        h[-1, 2, 4:] = 0
        h[-10:-7, 3, 4:] = 0
        empty = context(0, NAMES, h)
        self.assertEqual(empty.features.shape, (0, len(FIELDS)))
        self.assertEqual(empty.meta["eligible"], 0)
        h = history()
        h[:, 1, 5] = 1000
        h[-12:, 2, 5] = 1200
        p = context(0, NAMES, h)
        np.testing.assert_array_equal(p.ids, [3])
        self.assertTrue(np.isfinite(p.features).all())

    def test_timestamp_boundary_and_order(self):
        x = history()
        x[-1, 2, 3] = 1.2
        x[-1, 2, 1] = 1.2
        p = context(36, NAMES, x)
        self.assertAlmostEqual(p.features[1, FIELDS.index("ret_1h")], 0.2)
        self.assertEqual(p.prices[1], 1.2)
        self.assertGreater(p.features[1, FIELDS.index("relative_1h")], 0)
        self.assertRaises(ValueError, context, 0, NAMES, x[:-1])
        self.assertRaises(ValueError, context, 0, NAMES[::-1], x)
        self.assertRaises(ValueError, context, 1, NAMES, x)
        self.assertRaises(
            ValueError, context, 0, NAMES + ("ZZZUSDC",), np.zeros((288, 6, 9))
        )
