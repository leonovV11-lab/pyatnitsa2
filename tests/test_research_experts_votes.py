import unittest
from dataclasses import replace

import numpy as np
from test_research_experts_data import history

from research_experts_data import CLOSE, MARK, WARM, Q
from research_experts_votes import NAMES, advice, cap, combine, weights


def rising(p):
    x = p.x.copy()
    for j in range(len(x)):
        x[j, :, :6] = 100 + j
        x[j, :, MARK] = 100 + j
    return replace(p, x=x)


class AdviceTests(unittest.TestCase):
    def test_each_expert_is_causal_at_the_previous_close(self):
        p = rising(history())
        alt = p.x.copy()
        alt[WARM:, :, :6] = 50.0
        alt[WARM:, :, MARK] = 50.0
        alt[WARM:, :, Q] = 10
        before = advice(p)
        after = advice(replace(p, x=alt))
        self.assertEqual(len(before), 8)
        for k in NAMES:
            np.testing.assert_equal(before[k][0], after[k][0])
            self.assertTrue(np.all(before[k].sum(1) <= 1.0 + 1e-12))
            self.assertTrue(np.isfinite(before[k]).all())
            self.assertEqual(after[k][1].sum(), 0)
        np.testing.assert_equal(before["core"][0], [0, 0.5, 0.5, 0])
        np.testing.assert_allclose(before["wide"][0], [1 / 3, 1 / 3, 1 / 3, 0])
        self.assertEqual(before["recovery"][0].sum(), 0)

    def test_illiquidity_missing_quotes_and_extreme_prints(self):
        p = rising(history())
        alt = p.x.copy()
        alt[WARM - 10, 0, :] = np.nan
        alt[WARM - 1, 1, Q] = 99999
        alt[WARM - 14 : WARM, 2, Q] = 200000
        alt[WARM - 50, 3, :6] *= 4
        alt[WARM - 50, 3, MARK] *= 4
        for book in advice(replace(p, x=alt)).values():
            self.assertEqual(book[0].sum(), 0.0)

    def test_prior_performance_join_never_uses_the_future(self):
        nav = np.ones((201, 8)) * 1000
        nav[10:, 1] = 1800
        nav[10:, 2] = 700
        nav[20:, 2] = 1000
        a = weights(nav)
        np.testing.assert_allclose(a[:28], 1 / 9)
        self.assertGreater(a[28, 1], a[28, 0])
        self.assertLess(a[28, 2], a[28, 0])
        self.assertAlmostEqual(a[115, 1], a[115, 0])
        b = nav.copy()
        b[90:] = 1
        np.testing.assert_equal(a[:90], weights(b)[:90])
        self.assertTrue(np.all(a >= 0))
        self.assertTrue(np.allclose(1, a.sum(1)))
        with self.assertRaises(ValueError):
            weights(nav[:, :7])

    def test_groups_and_asset_limits_do_not_recycle_excess(self):
        p = rising(history())
        x = np.array([0.5, 0.25, 0.125, 0.125])
        w = cap(x, p.x[:WARM, :, CLOSE], True)
        np.testing.assert_allclose(w, [0.35, 0.15, 0, 0], atol=1.0e-12)
        np.testing.assert_allclose(
            cap(x, p.x[:WARM, :, CLOSE], False), [0.35, 0.25, 0.125, 0.125]
        )
        z = np.arange(12, 0, -1) / 78
        y = cap(z, np.ones((30, 12)), False)
        self.assertEqual(np.count_nonzero(y), 8)
        with self.assertRaises(ValueError):
            cap(np.array([0.8, 0.4]), np.ones((29, 2)), False)

    def test_combination_nets_assets_before_trading(self):
        p = rising(history())
        views = advice(p)
        nav = np.full((p.days + 1, 8), 1000.0)
        base = combine(p, views, nav, "adaptive")
        self.assertEqual(base.shape, (p.days, 4))
        self.assertTrue(np.all(base.sum(1) <= 0.5 + 1e-9))
        other = p.x.copy()
        other[WARM, :, :6] = 80
        other[WARM, :, MARK] = 80
        q = replace(p, x=other)
        np.testing.assert_allclose(combine(q, advice(q), nav, "adaptive")[0], base[0])
        with self.assertRaises(ValueError):
            combine(p, views, nav, "best")
