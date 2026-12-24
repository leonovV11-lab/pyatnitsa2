import unittest
from dataclasses import replace

import numpy as np

from research_forecast_data import (
    FIRST,
    WARM,
    WEEK,
    Panel,
    past,
    realized,
    training_bounds,
)
from research_forecast_model import condition, features, fit, leverage, predict

NAMES = ("ADA", "BTC", "ETH", "SOL", "XRP")


def make_panel(weeks=214, venue="binance"):
    rng = np.random.default_rng(1238)
    h = WARM + 7 * weeks
    n = len(NAMES)
    z = np.exp(np.cumsum(rng.normal(0.0005, 0.018, (h, n)), axis=0))
    x = np.full((h, n, 9), np.nan)
    x[:, :, :3] = z[:, :, None]
    x[:, :, 3] = z * 1.012
    x[:, :, 4] = z * 0.988
    x[:, :, 5] = x[:, :, 7] = z
    x[:, :, 6] = rng.uniform(2.1e6, 1.2e7, (h, n))
    return Panel(venue, FIRST - 210 * WEEK, NAMES, x)


class ForecastModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = make_panel()
        cls.model = fit(cls.p, FIRST)

    def test_forward_only(self):
        self.assertEqual(
            training_bounds(FIRST),
            (FIRST - 210 * WEEK, FIRST - 54 * WEEK, FIRST - 53 * WEEK, FIRST - WEEK),
        )
        x = self.p.x.copy()
        x[-28:, :, :6] *= 5
        x[-28:, :, 7] *= 5
        x[-28:, :, 6] = 1
        p = replace(self.p, x=x)
        np.testing.assert_equal(past(p, FIRST), past(self.p, FIRST))
        self.assertEqual(self.model.digest(), fit(p, FIRST).digest())
        with self.assertRaises(ValueError):
            past(p, FIRST + 2)
        with self.assertRaises(ValueError):
            fit(p, FIRST - 2 * WEEK)

    def test_instruments_and_estimates(self):
        tape = past(self.p, FIRST)
        m = condition(tape, NAMES)
        a = features(tape, m)
        out = predict(self.model, NAMES, a)
        self.assertEqual(len(out), len(NAMES))
        self.assertGreater(len({z["p_up"] for z in out}), 1)
        for z in out:
            self.assertAlmostEqual(z["p_up"] + z["p_down"] + z["p_flat"], 1.0)
            self.assertLessEqual(z["p_net"], z["p_up"] + 1e-12)
            self.assertLessEqual(z["low"], z["median"])
            self.assertLessEqual(z["median"], z["high"])
            self.assertEqual(z["train_count"], 156)
            self.assertEqual(z["cal_count"], 52)
        self.assertEqual(
            [out[2]], predict(self.model, (NAMES[2],), features(tape[:, 2:3], m))
        )
        self.assertFalse(leverage("JUP"))
        self.assertTrue(leverage("BTCUP"))

    def test_gaps_cold_asset(self):
        tail = past(self.p, FIRST).copy()
        m = condition(tail, NAMES)
        tail[-1, 0, :] = np.nan
        tail[-2, 1, :] = np.nan
        names = (*NAMES[:-1], "XYZ")
        out = predict(self.model, names, features(tail, m))
        self.assertEqual(out[0]["status"], "no_quote")
        self.assertIsNone(out[0]["p_up"])
        self.assertEqual(out[1]["status"], "cold")
        self.assertIsNotNone(out[1]["p_up"])
        self.assertEqual(out[-1]["train_count"], 0)
        self.assertEqual(out[-1]["status"], "pooled")
        self.assertFalse(any(out[i]["eligible"] for i in (0, 1, 4)))

    def test_outcome_uses_execution_clock(self):
        x = self.p.x.copy()
        start = len(x) - 28
        x[start, 0, 1] *= 1.01
        x[start + 6, 1, 0] = np.nan
        y = realized(replace(self.p, x=x), FIRST)
        self.assertAlmostEqual(y[0], x[start + 6, 0, 0] / x[start, 0, 1] - 1)
        self.assertTrue(np.isnan(y[1]))

    def test_bad_panels(self):
        x = self.p.x.copy()
        x[0, 0, 5] = 0
        with self.assertRaises(ValueError):
            replace(self.p, x=x)
        with self.assertRaises(ValueError):
            replace(self.p, names=("ADA",) * 5)
        with self.assertRaises(ValueError):
            replace(self.p, first=FIRST - 1)
        with self.assertRaises(ValueError):
            replace(self.p, venue="anything")
