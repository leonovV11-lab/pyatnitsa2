"""An alternative that performs well on the same week may not influence the decision."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_options_data import market

from research_experts_data import WARM
from research_joint_policy import (
    ACTIONS,
    HISTORY,
    MODES,
    Performance,
    assess,
    combine,
    library,
    route,
    score,
)
from research_options_policy import N


def stats(n=108):
    dims = (n, len(ACTIONS))
    return Performance(
        np.zeros(dims), np.zeros(dims, bool), np.ones(dims, bool), np.zeros(dims, bool)
    )


class Choice(unittest.TestCase):
    def setUp(self):
        self.x = stats()
        self.offers = np.zeros((108, N, 16))
        for k in range(N):
            self.offers[:, k, 2 * k : 2 * k + 2] = 0.5

    def test_all_integer_pairs_and_combined_cap(self):
        self.assertEqual(len(ACTIONS), 45)
        self.assertEqual(ACTIONS[0], (-1, -1))
        self.assertEqual(len(set(ACTIONS)), 45)
        q = self.offers[0].copy()
        q[1] = q[0]
        table = combine(q)
        self.assertEqual(table[ACTIONS.index((0, 1)), 0], 0.5)
        self.assertEqual(table[ACTIONS.index((-1, 0)), 0], 0.25)
        self.assertTrue((table.sum(1) <= 1).all())
        self.assertTrue((np.count_nonzero(table, axis=1) <= 8).all())
        with self.assertRaises(ValueError):
            combine(np.ones_like(q))

    def test_both_risk_and_tail_are_measured_on_the_combination(self):
        wins = self.x.hits.copy()
        gain = self.x.result.copy()
        gain[:104, 1] = 0.02
        gain[3, 1] = 0.20
        gain[4, 1] = 0.40
        gain[5:16, 1] = -0.10
        wins[3:5, 1] = True
        p = replace(self.x, result=gain, hits=wins)
        targets = combine(self.offers[104])
        base = score(p, 104, targets, np.zeros(16), "primary")
        self.assertEqual(base[0], 0)
        expected = (
            (91 * 0.02 - 11 * 0.1) / 104
            + 0.025 * (2 - 11) / 104
            - 0.10 * 0.10
            - 0.0035 * 0.5
        )
        self.assertAlmostEqual(base[1], expected)
        self.assertGreater(score(p, 104, targets, np.zeros(16), "mean")[1], base[1])
        self.assertGreater(score(p, 104, targets, np.zeros(16), "lean")[1], base[1])
        self.assertEqual(score(p, 104, targets, np.zeros(16), "frequency")[1], 2 / 104)

    def test_preceding_weeks_only_and_safety_filters(self):
        a = self.x.result.copy()
        a[:104, 1] = 0.06
        p = replace(self.x, result=a, hits=a >= 0.05)
        target, codes = route(p, self.offers, 104, "primary")
        self.assertEqual(codes[0], 1)
        self.assertEqual(target[0, 0], 0.25)
        b = a.copy()
        b[104:, 1] = -1
        check, other = route(
            replace(p, result=b, hits=b >= 0.05), self.offers, 104, "primary"
        )
        self.assertEqual(codes[0], other[0])
        np.testing.assert_array_equal(target[0], check[0])
        risk = p.bad.copy()
        risk[3, 1] = True
        self.assertEqual(
            route(replace(p, bad=risk), self.offers, 104, "primary")[1][0], 0
        )
        risk = p.bad.copy()
        risk[104, 1] = True
        self.assertEqual(
            route(replace(p, bad=risk), self.offers, 104, "primary")[1][0], 1
        )
        sparse = p.active.copy()
        sparse[25:104, 1] = False
        self.assertEqual(
            route(replace(p, active=sparse), self.offers, 104, "primary")[1][0], 0
        )
        for t in (0, HISTORY - 1, len(a)):
            with self.assertRaises(ValueError):
                route(p, self.offers, t, "primary")
        with self.assertRaises(ValueError):
            route(p, self.offers, 104, "backward")

    def test_cash_wins_on_ties(self):
        for mode in MODES:
            target, codes = route(self.x, self.offers, 104, mode)
            self.assertFalse(target.any())
            self.assertEqual(codes, [0] * 4)
        self.assertFalse(self.x.bad.flags.writeable)
        with self.assertRaises(ValueError):
            replace(self.x, result=np.full_like(self.x.result, -1.01))

    def test_prices_after_cutoff_do_not_change_prior_account_history(self):
        p = market(weeks=5)
        z = library(p)
        base = assess(p, z)
        self.assertEqual(base.result.shape, (5, 45))
        self.assertEqual(set(base.trace), {"base", "stress"})
        for rows in base.trace.values():
            self.assertEqual(len(rows), 45)
            for book in rows:
                self.assertEqual(len(book), 5)
                for w, row in enumerate(book):
                    self.assertAlmostEqual(row["net"], row["gross"] - row["cost"])
                    self.assertEqual(
                        row["open_start"], book[w - 1]["open_end"] if w else 0
                    )
                    self.assertAlmostEqual(
                        row["start_nav"], book[w - 1]["end_nav"] if w else 1000.0
                    )
        self.assertFalse(base.result[:, 0].any())
        self.assertFalse(base.active[:, 0].any())
        x = p.x.copy()
        x[WARM + 3 * 7 :, :, :6] *= 0.3
        x[WARM + 3 * 7 :, :, 7] *= 0.3
        alt = replace(p, x=x)
        views = library(alt)
        np.testing.assert_array_equal(views[:4], z[:4])
        other = assess(alt, views)
        np.testing.assert_array_equal(base.result[:3], other.result[:3])
        self.assertTrue(np.any(base.result[3:] != other.result[3:]))
