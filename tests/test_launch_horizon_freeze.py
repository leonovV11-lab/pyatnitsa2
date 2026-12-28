import unittest

import numpy as np

from research_launch_horizon import assemble
from research_launch_panel import WEEK


class NoOutcomes(unittest.TestCase):
    def test_frozen_fields_require_only_closed_bars(self):
        d = {
            "week": 103,
            "names": np.array(["A", "B"]),
            "tick": np.array([0, 0]),
            "asset": np.arange(2),
            "eligible": np.array([True, False]),
            "features": np.arange(4).reshape(2, 2),
            "turnover": np.ones(2),
            "reference": np.ones(2),
        }
        bars = np.ones((WEEK, 2, 9))
        one = assemble(d, bars, np.arange(2), prediction_only=True)
        self.assertNotIn("net", one)
        self.assertNotIn("early", one)
        other = assemble(
            d, np.concatenate((bars, -bars)), np.arange(2), prediction_only=True
        )
        for k, r in one.items():
            np.testing.assert_array_equal(other[k], r)
