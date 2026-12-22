"""Only earlier complete bars may decide whether to risk the shared capital."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_options_data import market

from research_experts_data import DAY, WARM, Q
from research_pairwise_book import inputs, replay
from research_vote_signals import extend, panel, route, setup, unit_results


class Signals(unittest.TestCase):
    def setUp(self):
        self.p = market(n=12, weeks=6)

    def test_partial_future_mutation_does_not_change_this_decision(self):
        p = self.p
        x = p.x.copy()
        x[WARM + 14 :] = np.nan
        a = setup(p, 2)
        b = setup(replace(p, x=x), 2)
        self.assertTrue(a[0])
        self.assertEqual(a[1].shape, (204,))
        np.testing.assert_array_equal(a[1][::2], ~a[1][1::2])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])
        np.testing.assert_array_equal(a[2].sum(1), [1, 1, 1])
        with self.assertRaises(ValueError):
            setup(p, -1)
        with self.assertRaises(ValueError):
            setup(p, 6)

    def test_broken_inputs_abstain_and_ineligible_assets_never_enter(self):
        p = self.p
        for slot in [p.names.index("BTC"), p.names.index("ETH")]:
            x = p.x.copy()
            x[0, slot, :] = np.nan
            r, b, a = setup(replace(p, x=x), 0)
            self.assertFalse(r)
            self.assertFalse(b.any())
            self.assertEqual(a.sum(), 0)
        x = p.x.copy()
        x[WARM - 1, 4, Q] = 100.0
        x[WARM - 65, 5, :] = np.nan
        r, _, a = setup(replace(p, x=x), 0)
        self.assertTrue(r)
        self.assertEqual(a[:, 4:6].sum(), 0)
        x = x.copy()
        x[WARM - 1, 7:, Q] = 100.0
        self.assertFalse(setup(replace(p, x=x), 0)[0])

    def test_prior_ranges_may_be_missing_only_with_contemporary_mark(self):
        p = self.p
        i = p.names.index("BTC")
        x = p.x.copy()
        x[[WARM - 14, WARM - 8], i, 3:7] = np.nan
        v = setup(replace(p, x=x), 0)
        self.assertTrue(v[0])
        self.assertTrue(np.all(v[1][::2] != v[1][1::2]))
        for day in (WARM - 7, WARM - 50):
            y = x.copy()
            y[day, i, 3:7] = np.nan
            self.assertFalse(setup(replace(p, x=y), 0)[0])
        y = p.x.copy()
        y[WARM - 7, i, 3:7] = np.nan
        self.assertFalse(setup(replace(p, x=y), 0)[0])
        y = p.x.copy()
        y[WARM - 21, i, :] = np.nan
        self.assertFalse(setup(replace(p, x=y), 0)[0])

    def test_constant_market_no_invalid_numerics_and_distinct_assets(self):
        p = self.p
        x = np.repeat(p.x[:1], len(p.x), axis=0)
        with np.errstate(all="raise"):
            ok, bits, target = panel(replace(p, x=x))
        self.assertTrue(ok.all())
        self.assertEqual(target.shape, (3, 6, 12))
        self.assertTrue(np.all((target > 0).sum(2) == 4))
        np.testing.assert_array_equal(bits[:, ::2], ~bits[:, 1::2])

    def test_fixed_labels_reconcile_and_compounded_path_uses_surviving_cash(self):
        p = self.p
        periods = inputs(p)
        _, _, target = panel(p)
        raw, hit = unit_results(p, periods, target)
        self.assertEqual(raw.shape, (2, 3, 6))
        actions = np.array([0, 2, -1, 1, 1, 0])
        y = route(target, actions)
        self.assertEqual(y[2].sum(), 0)
        np.testing.assert_array_equal(y[3], target[1, 3])
        for c, key in enumerate(("base", "stress")):
            for j, (week, marks) in enumerate(periods):
                slot = (j + 1) % 3
                w = replay(week, [(week, marks)], target[slot, j : j + 1], key)[
                    "weeks"
                ][0]
                self.assertEqual(w["ratio"], raw[c, slot, j])
                self.assertEqual(w["hit"], hit[c, slot, j])
            ledger = replay(p, periods, y, key)
            self.assertEqual(ledger["weeks"][2]["ratio"], 0.0)
            self.assertEqual(
                ledger["weeks"][3]["start_nav"], ledger["weeks"][1]["end_nav"]
            )
        with self.assertRaises(ValueError):
            route(target, actions * 2)

    def test_append_week_requires_exact_overlap_and_correct_first_day(self):
        p = self.p
        start = p.first + DAY * p.days
        extra = np.concatenate([p.x[-7:], p.x[-7:]])
        a = extend(p, p.names, start - 7 * DAY, extra)
        self.assertEqual(a.days, p.days + 7)
        np.testing.assert_array_equal(panel(a)[1][:-1], panel(p)[1])
        with self.assertRaises(ValueError):
            extend(p, p.names, start - 7 * DAY + 1, extra)
        with self.assertRaises(ValueError):
            extend(p, p.names[::-1], start - 7 * DAY, extra)
        extra[1, 1, 1] *= 1.0001
        with self.assertRaises(ValueError):
            extend(p, p.names, start - 7 * DAY, extra)
