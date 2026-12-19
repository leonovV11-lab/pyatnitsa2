"""Only earlier, settled weeks may contribute labels. Gains are capped only in prediction."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_breadth_data import fixture

from research_breadth_data import HISTORY, WEEK
from research_breadth_features import FEATURES, context
from research_breadth_model import (
    HORIZONS,
    SCHEDULES,
    Rolling,
    fit,
    forecasts,
    rankings,
    raw_stats,
    returns,
)


class ModelTest(unittest.TestCase):
    def test_calendar_grace_does_not_consume_next_slot(self):
        self.assertEqual(len(SCHEDULES), 16)
        for h, offset, ticks in SCHEDULES:
            self.assertEqual(ticks[0], offset)
            self.assertIn(h, HORIZONS)
            for i, t in enumerate(ticks):
                after = ticks[i + 1] if i + 1 < len(ticks) else WEEK
                self.assertLess((t + h) * 6 + 3 + 2, after * 6)

    def test_missing_buy_missing_sale_and_grace(self):
        p = fixture()
        x = p.x.copy()
        x[HISTORY, 0] = np.nan
        x[HISTORY + 3, 1] = np.nan
        x[HISTORY + 3, 2] = np.nan
        x[HISTORY + 3, 2, 2] = 250
        p = replace(p, x=x)
        r = returns(p, 0, 3)
        self.assertEqual(r.base[0, 0], 1)
        self.assertFalse(r.active[0, 0])
        self.assertEqual(r.base[0, 1], 0)
        self.assertEqual(r.stress[0, 1], 0)
        self.assertAlmostEqual(r.base[0, 2], 250 / x[HISTORY, 2, 0] * 0.998 * 0.9985 / 1.002 / 1.0015)
        self.assertEqual(r.base.shape, (28, len(p.names)))

    def test_labels_do_not_clip_losses_or_count_many_coins_as_many_weeks(self):
        p = fixture()
        ctx = context(p, 0, True)
        ret = returns(p, 0, 3)
        v = replace(ret, base=ret.base * 0, stress=ret.stress * 0)
        z = raw_stats(ctx, v, 3)
        np.testing.assert_array_equal(z.mean, [-1.0, 0.0, 1.0])
        self.assertTrue(z.present.any())
        v = replace(ret, base=ret.base * 5, stress=ret.stress * 5)
        g = raw_stats(ctx, v, 3)
        np.testing.assert_array_equal(g.mean, [0.25, 1.0, 0.0])
        trained = fit([z, g] * 13)
        self.assertEqual(trained.weeks, 26)
        a, b = forecasts(trained, ctx)
        self.assertEqual(a.shape, b.shape)
        self.assertTrue((a[ctx.valid, 0] < 0).all())
        self.assertTrue((b[ctx.valid, 0] < 0).all())
        self.assertTrue(np.all(np.isfinite(a)))

    def test_rolling_history_is_bounded_and_chronological(self):
        p = fixture()
        ctx = context(p, 0, True)
        model = Rolling()
        y = {h: raw_stats(ctx, returns(p, 0, h), h) for h in HORIZONS}
        for w in range(60):
            now = p.first + w * 604800
            self.assertEqual(model.before(now)[3].weeks, min(w, 52))
            model.observe(now, y)
        with self.assertRaises(ValueError):
            model.before(now)
        with self.assertRaises(ValueError):
            model.observe(now, y)
        with self.assertRaises(ValueError):
            model.observe(now + 604800, {})
        with self.assertRaises(ValueError):
            model.before(now + 2 * 604800)

    def test_forecast_suppresses_untrained_and_reserved_buys(self):
        p = fixture()
        c = context(p, 0, True)
        cold = rankings(c, fit([]), np.ones(len(p.names), bool))
        self.assertGreater(np.count_nonzero(cold), 0)
        self.assertFalse(cold[:, 3:].any())
        self.assertFalse(cold[:, :, 1:].any())
        self.assertFalse(rankings(c, fit([]), np.zeros(len(p.names), bool)).any())
        self.assertEqual(c.x.shape[-1], len(FEATURES))
