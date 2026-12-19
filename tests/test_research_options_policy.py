"""Cross-sectional portfolios and risk forecasts stay on their side of the Monday cutoff."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_options_data import market, surface

from research_options_data import DAY, WARM
from research_options_policy import (
    BASKETS,
    NEIGHBORS,
    N,
    Record,
    baskets,
    choose,
    context,
    labels,
    ranks,
)


class WeeklyTests(unittest.TestCase):
    def setUp(self):
        self.p = market()
        self.v = surface(self.p)
        self.at = self.p.first
        self.ctx = context(self.p, self.v, 0, 0)

    def test_orders_bounded_and_limited_by_observed_activity(self):
        t = baskets(self.p, 0)
        self.assertEqual(N, len(BASKETS))
        self.assertEqual(t.shape, (8, 10))
        self.assertTrue(np.all((t >= 0) & (t <= 0.5)))
        self.assertTrue((t.sum(1) <= 1).all())
        self.assertGreater(t.sum(), 2)
        x = self.p.x.copy()
        x[WARM - 1, 0, 6] = 999_999
        x[WARM - 20, 1] = np.nan
        x[WARM - 29 : WARM, 2, 6] = 2_999_999
        stale = baskets(replace(self.p, x=x), 0)
        self.assertFalse(stale[:, :3].any())
        with self.assertRaises(ValueError):
            baskets(self.p, -1)

    def test_future_spot_and_volatility_do_not_change_today(self):
        x = self.p.x.copy()
        x[WARM:, :, :6] *= 1.6
        x[WARM:, :, 7] *= 1.6
        v = self.v.x.copy()
        v[239:] *= 2
        q = replace(self.p, x=x)
        vv = replace(self.v, x=v)
        np.testing.assert_array_equal(context(q, vv, 0, 0), self.ctx)
        np.testing.assert_array_equal(baskets(q, 0), baskets(self.p, 0))
        self.assertFalse(
            np.array_equal(context(q, vv, 1, 0), context(self.p, self.v, 1, 0))
        )

    def test_hypothetical_cash_isolated_costs_and_missing_exit(self):
        t = baskets(self.p, 0)
        x = self.p.x.copy()
        for j in (0, 1, 2, 5, 7):
            x[WARM:, :, j] = 100.0
        x[WARM:, :, 3] = 101.0
        x[WARM:, :, 4] = 99.0
        q = replace(self.p, x=x)
        y, lost = labels(q, 0, t)
        self.assertFalse(lost.any())
        self.assertEqual(y.shape, (2, N))
        self.assertTrue((y[1] <= y[0]).all())
        self.assertLess(y[0, 0], -0.0069)
        self.assertGreater(y[0, 0], -0.009)
        bad = q.x.copy()
        bad[WARM + 6] = np.nan
        self.assertLess(labels(replace(q, x=bad), 0, t)[0][0, 0], -0.999)
        no = q.x.copy()
        no[WARM] = np.nan
        np.testing.assert_array_equal(
            labels(replace(q, x=no), 0, t)[0], np.zeros((2, N))
        )
        with self.assertRaises(ValueError):
            labels(q, 0, np.ones_like(t))

    def test_cold_start_eligibility_and_no_lookahead(self):
        payout = np.zeros((2, N))
        payout[:, 0] = 0.08
        payout[:, 3] = 0.061
        payout[:, 4] = 0.22
        payout[1, 4] = -0.004
        hist = [Record(self.at + i * DAY * 7, self.ctx, payout) for i in range(-24, 0)]
        a = baskets(self.p, 0)
        self.assertFalse(
            choose(hist[:-1], self.at - 7 * DAY, self.ctx, a, "index")[0].any()
        )
        action, decision = choose(hist, self.at, self.ctx, a, "index")
        self.assertEqual(decision["chosen"], [0, 3])
        self.assertEqual(len(decision["neighbors"]), NEIGHBORS)
        np.testing.assert_array_equal(action, 0.5 * (a[0] + a[3]))
        for clock in (self.at - 7 * DAY, self.at + 7 * DAY):
            with self.assertRaises(ValueError):
                choose(hist, clock, self.ctx, a, "index")
        with self.assertRaises(ValueError):
            choose(hist[:-2] + hist[-1:], self.at, self.ctx, a, "index")
        with self.assertRaises(ValueError):
            choose(hist, self.at, self.ctx, a, "invalid")

    def test_conditional_history_uses_prices_even_if_options_are_missing(self):
        self.assertEqual(self.ctx.shape, (10,))
        val = self.ctx.copy()
        val[-1] = np.nan
        hist = [
            Record(self.at + i * DAY * 7, val, np.full((2, N), 0.09))
            for i in range(-25, 0)
        ]
        self.assertFalse(
            choose(hist, self.at, val, baskets(self.p, 0), "index")[0].any()
        )
        self.assertTrue(
            choose(hist, self.at, val, baskets(self.p, 0), "price")[0].any()
        )
        self.assertTrue(
            choose(hist, self.at, val, baskets(self.p, 0), "unconditional")[0].any()
        )
        self.assertTrue(
            choose(hist, self.at, val, baskets(self.p, 0), "majors")[0].any()
        )

    def test_nearest_24_and_loss_sensitivity(self):
        self.assertEqual(NEIGHBORS, 24)
        values = np.full((2, N), 0.03)
        history = []
        for i in range(-105, 0):
            x = self.ctx.copy()
            x[8] = x[8] + abs(i)
            history.append(Record(self.at + i * DAY * 7, x, values))
        _, out = choose(history, self.at, self.ctx, baskets(self.p, 0), "index")
        self.assertEqual(len(out["neighbors"]), 24)
        self.assertEqual(min(out["neighbors"]), self.at - 24 * DAY * 7)
        q = np.full((24, 2, N), 0.03)
        q[-1, 1, 0] = -1
        q[-1, :, 1] = 50.0
        q[-1, :, 2] = 0.25
        scores = ranks(q)
        self.assertLess(scores[0], 0)
        self.assertAlmostEqual(scores[1], scores[2])
        self.assertGreater(scores[3], 0)
        with self.assertRaises(ValueError):
            ranks(q[:3])

    def test_anchor_cannot_be_a_low_beta_residual_to_itself(self):
        p = self.p
        x = p.x.copy()
        btc = p.names.index("BTC")
        c = np.exp(np.arange(len(x)) * 0.00005) * 100
        for field in (0, 1, 2, 3, 4, 5, 7):
            x[:, :, field] = 100
            x[:, btc, field] = c
        self.assertEqual(baskets(replace(p, x=x), 0)[6, btc], 0)

    def test_writeoff_preserves_pnl_without_hit_bonus(self):
        p = self.p
        x = p.x.copy()
        btc, eth = p.names.index("BTC"), p.names.index("ETH")
        for i in (0, 1, 2, 3, 4, 5, 7):
            x[WARM, (btc, eth), i] = 100
            x[WARM + 6, eth, i] = 220
        x[WARM + 6, btc] = np.nan
        value, lost = labels(replace(p, x=x), 0, baskets(p, 0))
        self.assertTrue(lost[:, 0].all())
        self.assertGreater(value[:, 0].min(), 0.05)
        pay = np.stack([value] * 24)
        flags = np.stack([lost] * 24)
        self.assertAlmostEqual(ranks(pay)[0] - ranks(pay, flags)[0], 0.04)
        with self.assertRaises(ValueError):
            ranks(pay, flags[:1])

    def test_single_winner_uses_half_capital(self):
        x = np.zeros((2, N))
        x[:, 0] = 0.06
        history = [Record(self.at + i * DAY * 7, self.ctx, x) for i in range(-26, 0)]
        target, choice = choose(history, self.at, self.ctx, baskets(self.p, 0), "price")
        self.assertEqual(choice["chosen"], [0])
        self.assertEqual(target.sum(), 0.5)
