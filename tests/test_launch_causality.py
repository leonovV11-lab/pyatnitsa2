import unittest

import numpy as np

from research_launch_causality import subset


class PointInTime(unittest.TestCase):
    def test_fields_exclude_final_outcomes_and_future_names(self):
        x = {
            "tick": np.array([0, 288, 576, 864]),
            "asset": np.array([1, 2, 3, 4]),
            "net": np.arange(4),
            "early": np.zeros(4),
            "features": np.arange(8.0).reshape(4, 2),
            "momentum": np.zeros((4, 5)),
            "background": np.zeros((4, 2)),
            "turnover": np.ones(4),
            "parent": np.array("x"),
            "select": np.ones(4, bool),
            "week": 2,
        }
        c = {
            "spot": np.ones((42, 16)),
            "keys": np.array("x"),
            "week": 2,
            "news": np.ones((42, 11)),
        }
        part, z = subset(x, c, 288)
        self.assertNotIn("net", part)
        self.assertNotIn("early", part)
        self.assertNotIn("news", z)
        np.testing.assert_array_equal(part["asset"], [1, 2])
        self.assertTrue(np.isnan(z["spot"][7:]).all())
        np.testing.assert_array_equal(z["spot"][:7], np.ones((7, 16)))
        np.testing.assert_array_equal(c["spot"], np.ones((42, 16)))
