"""Cross-section labels and one-wallet replay agree on costs, volume and delayed settlement."""

import unittest
from dataclasses import replace
from decimal import Decimal

import numpy as np
from test_research_options_data import market

from research_experts_data import WARM, Q, previous
from research_joint_study import sensitivity
from research_pairwise_book import inputs, outcome, replay
from research_pairwise_data import window


class Replay(unittest.TestCase):
    def setUp(self):
        self.p = market(n=6, weeks=5)

    def test_learning_outcomes_are_isolated_cash_returns_including_illiquidity(self):
        p = window(self.p, 1)
        x = p.x.copy()
        x[WARM + 5, 0, Q] = 20000
        x[WARM, 1, 1] = np.nan
        x[WARM + 6, 3, 0] = np.nan
        x[WARM + 2, 4, :] = np.nan
        x[WARM + 5, 5, Q] = np.nan
        x[WARM + 5, 5, 3:7] = np.nan
        s = replace(p, x=x)
        marks = previous(s)
        r = outcome(s, marks, np.arange(6))
        for j in range(6):
            target = np.zeros((7, 6))
            target[0, j] = 1.0
            from research_experts_book import Account
            from research_joint_liquidity import constrained

            answers = []
            for key in ("base", "stress"):
                a = Account(cash=Decimal(250), nav=Decimal(250), gross=Decimal(250))
                constrained(s, target, key, a, *marks, 0)
                answers.append(a.weeks[0]["ratio"])
            self.assertAlmostEqual(r[j], min(answers))
        self.assertLess(r[3], -0.99)
        self.assertLess(r[0], -0.9)
        with self.assertRaises(ValueError):
            outcome(s, marks, np.array([1, 1]))

    def test_money_moves_once_and_all_weeks_are_counted(self):
        t = np.zeros((5, 6))
        t[0:2, 0:4] = 0.25
        t[4, 0:2] = 0.5
        a = replay(self.p, inputs(self.p), t, "base")
        self.assertEqual(a["summary"]["trades"], 10)
        self.assertEqual(a["summary"]["idle"], 2)
        self.assertEqual(a["summary"]["flat_hits"], a["summary"]["hits"])
        self.assertTrue(all(w["open_end"] == 0 for w in a["weeks"]))
        self.assertEqual([x["week"] for x in a["trades"]], [0] * 4 + [1] * 4 + [4] * 2)
        self.assertEqual(a["weeks"][1]["start_nav"], a["weeks"][0]["end_nav"])
        b = sensitivity(
            self.p,
            np.repeat(t, 7, axis=0),
            "base",
            previous(self.p),
            Decimal(1000),
            limited=True,
        )
        self.assertLess(b["summary"]["trades"], a["summary"]["trades"])
        with self.assertRaises(ValueError):
            replay(self.p, inputs(self.p), 2 * t, "base")
        with self.assertRaises(ValueError):
            replay(self.p, inputs(self.p)[:-1], t, "base")
