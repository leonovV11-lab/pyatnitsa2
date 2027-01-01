import math
import unittest

import numpy as np

from research_launch_oracle_market import build
from research_launch_oracle_path import example, settle


def tape():
    x = np.ones((576, 1, 6))
    x[:, :, 4:] = 40000
    return x


def put(x, j, p, v=40000):
    x[288 + j, 0, :4] = p
    x[288 + j, 0, 4:] = v, v * p


class PathsTest(unittest.TestCase):
    def test_fee_and_boundaries(self):
        x = tape()
        put(x, 3, 1.30)
        m = build(x, [(0, 0)])
        picked = example(m, x, "alerts")
        self.assertEqual(len(picked), 1)
        p = picked[0]
        self.assertEqual((p["t"], p["s"], p["index"]), (0, 3, 0))
        self.assertGreater(p["pnl"], 50)
        self.assertTrue(249.99 < p["spent"] <= 250)
        self.assertAlmostEqual(p["proceeds"], 1.3 * 0.998 * 0.9985 * p["steps"] / 1e8)
        self.assertEqual(p["steps"], p["gross_steps"] * 998 // 1000)
        self.assertEqual(example(m, x, "hour"), [])
        self.assertIsNone(settle(x, 0, 0, 2, "open"))

    def test_cannot_reuse_cash_in_same_sale_bar(self):
        x = tape()
        put(x, 3, 1.05)
        put(x, 6, 1.05)
        m = build(x, [(0, 0), (3, 0)])
        self.assertEqual(len(example(m, x, "open")), 1)
        put(x, 7, 1.05)
        m = build(x, [(0, 0), (4, 0)])
        self.assertEqual(
            len(example(m, x, "alerts")), 1
        )  # previous close fails the guard
        paths = example(m, x, "open")
        self.assertEqual([(r["t"], r["s"]) for r in paths], [(0, 3), (4, 7)])
        self.assertTrue(all(r["pnl"] > 0 for r in paths))

    def test_partial_and_small(self):
        x = tape()
        put(x, 3, 2, 2000)
        p = settle(x, 0, 0, 3, "open")
        if p is None:
            self.fail("expected a sale")
        self.assertLessEqual(p["steps"], 20 * 10**8)
        self.assertGreater(p["spent"], 20)
        put(x, 3, 2, 900)
        self.assertIsNone(settle(x, 0, 0, 3, "open"))
        self.assertFalse(example(build(x, []), x, "open"))

    def test_stale_guard_and_missing(self):
        x = tape()
        put(x, 0, 0.98)
        put(x, 4, 1.5)
        self.assertIsNone(settle(x, 0, 0, 4, "liquid"))
        r = settle(x, 0, 0, 4, "open")
        if r is None:
            self.fail("expected an open-market purchase")
        self.assertGreater(r["pnl"], 0)
        x[292, 0, :] = np.nan
        self.assertIsNone(settle(x, 0, 0, 4, "open"))

    def test_exact_limit_and_sparse_history(self):
        x = tape()
        put(x, 3, 1.3)
        put(x, 1, 1.004)
        self.assertIsNone(settle(x, 0, 0, 3, "liquid"))
        self.assertIsNotNone(settle(x, 0, 0, 3, "open"))
        x = tape()
        x[:72, :, 4:] = 104
        put(x, 3, 1.4)
        got = example(build(x, [(0, 0)]), x, "alerts")
        self.assertAlmostEqual(got[0]["spent"], 12.48, places=5)
        x[287, 0, 4:] = 0
        self.assertIsNone(settle(x, 0, 0, 3, "liquid"))
        self.assertTrue(math.isfinite(got[0]["pnl"]))

    def test_hour_and_end(self):
        x = tape()
        put(x, 287, 1.3)
        m = build(x, [(264, 0)])
        self.assertGreater(sum(r["pnl"] for r in example(m, x, "hour")), 50)
        self.assertIsNone(settle(x, 0, 275, 287, "hour"))
        self.assertIsNotNone(settle(x, 0, 284, 287, "open"))
