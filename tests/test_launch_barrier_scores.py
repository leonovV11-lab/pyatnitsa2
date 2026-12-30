"""Market-time ranks, data embargo and separation from future outcomes."""

import unittest
from unittest.mock import patch

import numpy as np

from research_launch_barrier_fit import Model
from research_launch_barrier_scores import design, hydrate, rolling
from research_launch_day_source import DAY
from research_launch_okx_source import START


def table():
    t = np.repeat(np.arange(START, START + DAY, 6), 3)
    n = len(t)
    x = np.ones((n, 13))
    x[:, 0] = 4.0
    x[:, 4] = -3.0
    return {
        "tick": t,
        "asset": np.tile(np.arange(3), n // 3),
        "x": x,
        "flow": np.ones((n, 6)) * 0.5,
        "rates": np.full((n, 3), np.nan),
        "limit": np.tile([10.0, 40.0, 200.0], n // 3),
        "fill": np.ones(n),
        "event": np.zeros(n),
        "net": np.full(n, -1.0),
    }


def fake_model(d, t):
    return Model(
        t,
        0.9,
        0.75,
        np.array([0.0, 0.0, 0.04, -0.01, 0.98, 0.22]),
        np.array([0.65, 0.10, 0.2]),
        {"x": len(d["tick"])},
    )


class Predictions(unittest.TestCase):
    def test_cash_order_resets_every_cross_section_even_with_missing_rate(self):
        z = table()
        z["flow"][:3] = np.nan
        d = design(z)
        self.assertEqual(d.shape, (144, 24))
        np.testing.assert_allclose(d[5, 19:21], [1.0, -1.0])
        with patch("research_launch_barrier_scores.fit", side_effect=fake_model):
            result, model = rolling(z, START, START + DAY)
            self.assertEqual(len(model), 1)
            np.testing.assert_equal(result["rank"][:3], [0, 0, 0])
            np.testing.assert_equal(result["candles_rank"][:3], [3, 2, 1])
            np.testing.assert_equal(result["rank"][3:], np.tile([3, 2, 1], 47))
            np.testing.assert_equal(result["takers_rank"], result["rank"])
            self.assertTrue(np.isnan(result["rates"]).all())
            z["net"][:] = 1.0
            z["event"][:] = -1.0
            other, _ = rolling(z, START, START + DAY)
            for k in ("rank", "p_hit", "candles_p_fill", "expected"):
                np.testing.assert_equal(result[k], other[k])

    def test_hydration_requires_key_identity_and_censoring(self):
        z = table()
        z["fill"][z["tick"] + 144 > START + DAY] = np.nan
        out = {"tick": z["tick"].copy(), "asset": z["asset"].copy()}
        from research_launch_barrier_event import LABELS

        for k in LABELS:
            out[k] = np.full(len(z["tick"]), np.nan)
        for k in ("fill", "net"):
            out[k] = z["fill"].copy()
        new = hydrate(z, out, START + DAY)
        self.assertTrue(np.isnan(new["net"][-1]))
        out["net"][-1] = 0.0
        self.assertRaises(ValueError, hydrate, z, out, START + DAY)
        out["net"][-1] = np.nan
        out["asset"][0] = 1
        self.assertRaises(ValueError, hydrate, z, out, START + DAY)

    def test_unsorted_universe_and_incomplete_tape_fail_closed(self):
        z = table()
        z["tick"][2] = z["tick"][1] + 6
        self.assertRaises(ValueError, rolling, z, START, START + DAY)
        z = table()
        z["flow"][0, 0] = np.nan
        self.assertRaises(ValueError, design, z)
