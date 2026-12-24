import unittest
from dataclasses import replace

import numpy as np
from test_research_forecast_model import NAMES, make_panel

from research_forecast_data import FIRST, WARM, WEEK, past, realized
from research_forecast_model import condition, features, fit


class Evidence(unittest.TestCase):
    def test_walk_through_clock(self):
        p = make_panel()
        q = p.section(FIRST, 3)
        self.assertEqual(q.days, 21)
        self.assertFalse(q.x.flags.writeable)
        self.assertEqual(q.index(FIRST), WARM)
        for i in range(3):
            stamp = FIRST + i * WEEK
            np.testing.assert_equal(past(q, stamp), past(p, stamp))
            np.testing.assert_equal(realized(q, stamp), realized(p, stamp))
        for a, n in [(FIRST, 5), (FIRST - 1, 1), (FIRST, 0)]:
            with self.assertRaises(ValueError):
                p.section(a, n)

    def test_embargo_and_calibration(self):
        p = make_panel()
        base = fit(p, FIRST)
        for stamp in [FIRST - WEEK, FIRST - 54 * WEEK]:
            k = p.index(stamp)
            x = p.x.copy()
            x[k, :, 1] *= 0.995
            changed = fit(replace(p, x=x), FIRST)
            self.assertEqual(changed.digest(), base.digest())
        x = p.x.copy()
        x[p.index(FIRST - 3 * WEEK), :, 1] *= 0.995
        altered = fit(replace(p, x=x), FIRST)
        np.testing.assert_equal(altered.pooled, base.pooled)
        np.testing.assert_equal(altered.local, base.local)
        self.assertNotEqual(altered.digest(), base.digest())

    def test_unseen_and_overflow(self):
        p = make_panel()
        z = past(p, FIRST).copy()
        z[:, 1] = np.nan
        f = features(z, condition(z, NAMES))
        self.assertFalse(f.complete.any())
        self.assertFalse(f.observed[1])
        self.assertTrue(f.observed[2])
        for value in (0.0, np.inf, -1.0):
            x = p.x.copy()
            x[-1, 1, 7] = value
            with self.assertRaises(ValueError):
                replace(p, x=x)
