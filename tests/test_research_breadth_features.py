"""Only earlier bars can define peers, contemporaneous context, or an actionable signal."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_breadth_data import fixture

from research_breadth_data import HISTORY, WEEK, reserved
from research_breadth_features import CELLS, FEATURES, context, neighbours


class PeerTest(unittest.TestCase):
    def test_graph_uses_earlier_four_weeks_excluding_last_three_days(self):
        p = fixture()
        a = neighbours(p, 0, False)
        self.assertEqual(len(a.ids), len(p.names))
        self.assertEqual(a.near.shape, (len(p.names), 5))
        self.assertFalse((np.arange(len(p.names))[:, None] == a.near).any())
        x = p.x.copy()
        x[HISTORY - 12 :] = x[HISTORY - 12 :, ::-1]
        z = neighbours(replace(p, x=x), 0, False)
        np.testing.assert_array_equal(a.near, z.near)
        np.testing.assert_array_equal(a.sigma, z.sigma)

    def test_current_and_future_candles_cannot_change_predictions(self):
        p = fixture()
        a = context(p, 1, False)
        x = p.x.copy()
        x[HISTORY + WEEK + 6 :] = x[HISTORY + WEEK + 6 :, ::-1]
        other = context(replace(p, x=x), 1, False)
        self.assertGreater(a.valid.sum(), 0)
        self.assertTrue(np.all(np.isfinite(a.x[a.valid])))
        self.assertEqual(a.x.shape, (28, len(p.names), len(FEATURES)))
        self.assertTrue(((a.cell >= 0) & (a.cell < CELLS)).all())
        np.testing.assert_array_equal(a.x[:7], other.x[:7])
        np.testing.assert_array_equal(a.cell[:7], other.cell[:7])
        self.assertTrue(np.any(a.x[7:] != other.x[7:]))

    def test_core_drops_held_out_columns_at_source(self):
        p = fixture()
        a = context(p, 0, True)
        x = p.x.copy()
        mask = np.array([reserved(k) for k in p.names])
        x[:, mask] = np.nan
        r = context(replace(p, x=x), 0, True)
        self.assertFalse(a.valid[:, mask].any())
        self.assertTrue(a.valid.any())
        np.testing.assert_array_equal(a.x, r.x)
        np.testing.assert_array_equal(a.cell, r.cell)

    def test_jump_across_one_missing_bar(self):
        p = fixture()
        x = p.x.copy()
        x[HISTORY - 20, 2] = np.nan
        x[HISTORY - 19 :, 2, :8] *= 5
        a = context(replace(p, x=x), 0, False)
        self.assertFalse(a.valid[0, 2])

    def test_empty_market_returns_cash(self):
        p = fixture()
        x = p.x.copy()
        x[:, 2:] = np.nan
        a = context(replace(p, x=x), 0, False)
        self.assertFalse(a.valid.any())
        self.assertTrue(np.all(a.x == 0))
        with self.assertRaises(ValueError):
            context(p, p.weeks, False)

    def test_illiquid_or_interrupted_assets(self):
        p = fixture()
        x = p.x.copy()
        x[HISTORY - 1, 2, 8:] *= 0.0001
        x[HISTORY - 2, 3] = np.nan
        x[HISTORY - 40 : HISTORY - 10, 4] = np.nan
        a = context(replace(p, x=x), 0, False)
        self.assertFalse(a.valid[0, 2:5].any())
        self.assertTrue(a.valid[0, 5:].any())
