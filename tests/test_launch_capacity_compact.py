import unittest
from unittest.mock import patch

import numpy as np

from research_launch_capacity_compact import calculate, verify
from research_launch_panel import WEEK


class Compact(unittest.TestCase):
    def test_uses_lookback_and_aligns_unsorted_symbols_across_ticks(self):
        x = {
            "tick": np.array([0, 0, 288]),
            "asset": np.array([1, 0, 1]),
            "turnover": np.array([6000.0, 12000.0, 6000.0]),
            "reference": np.array([50.0, 100.0, 50.0]),
            "week": 0,
            "features": np.zeros((3, 10)),
            "names": np.array(["A", "B"]),
        }

        def fixture(root, requests, *, training):
            self.assertTrue(training)
            answer = {}
            for symbol, t, n in requests:
                self.assertEqual((t, n), (-12, 1989))
                span = np.ones((n, 9))
                span[:, :4] = 100 if symbol == "A" else 50
                span[:, 4] = 10.0
                span[:, 5] = 10 * span[:, 0]
                answer[symbol, t, n] = span
            return answer

        with patch("research_launch_capacity_compact.windows", side_effect=fixture):
            a = calculate(None, {0: x}, size=1)[0]
            b = calculate(None, {0: x}, size=2)[0]
        np.testing.assert_allclose(a["entry_price"], [50.0, 100.0, 50.0])
        self.assertEqual(a["due"][2], WEEK - 48 - 288 + 1)
        self.assertEqual(a["checked"], 3)
        verify(a, b)
        b["entry_cap"][0] += 0.001
        with self.assertRaises(ValueError):
            verify(a, b)
