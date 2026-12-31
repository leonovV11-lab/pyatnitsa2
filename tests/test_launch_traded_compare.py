import unittest

import numpy as np

from research_launch_traded_compare import align, compare, summarize


class TestOverlap(unittest.TestCase):
    def test_moscow_utc8_midnight_uses_next_file(self):
        box = np.arange(576, dtype=float).reshape(576, 1, 1)
        one = box.copy()
        one[:288] += 2000
        x = align(
            ("Y", "X"),
            [
                (("X",), box[:288]),
                (("Y", "X"), np.concatenate((one[288:], box[288:]), 1)),
            ],
        )
        self.assertEqual(x.shape, (288, 2, 1))
        self.assertTrue(np.isnan(x[:228, 0, 0]).all())
        np.testing.assert_equal(x[:, 1, 0], np.arange(60, 348))
        self.assertEqual(x[228, 0, 0], 288)

    def test_duplicate_or_missing_time_tiles_are_refused(self):
        a = np.ones((288, 2, 6))
        with self.assertRaises(ValueError):
            align(("X",), [(("X", "X"), a)] * 2)
        with self.assertRaises(ValueError):
            align(("X",), [(("X", "Y"), a)])
        with self.assertRaises(ValueError):
            align(("X",), [(("X", "Y"), a[:111])] * 2)
        with self.assertRaises(ValueError):
            align(("X", "X"), [(("X", "Y"), a)] * 2)

    def test_cost_basis_changes_only_above_vwap(self):
        left = np.array(
            [
                [[1.0, 3, 1, 1, 1, 2]],
                [[1.0, 3, 1, 2, 1, 2]],
                [[1.0, 1, 1, 1, 0, 0]],
                [[1.0, 2, 1, 1, 1, 1]],
            ]
        )
        right = left.copy()
        right[:, 0, 0] = (1.5, 3.0, 1.0, 2.0)
        result = compare(right, left, left)
        self.assertEqual(result["before"]["ohlc_changed"], 3)
        self.assertEqual(result["after"]["ohlc_changed"], 0)
        self.assertEqual(result["entry_base_float_changed"], 2)
        self.assertEqual(result["matched_active"], 3)
        self.assertEqual(result["before"]["open_changed"], 3)
        right[1, 0, :] = np.nan
        with self.assertRaisesRegex(ValueError, "coverage"):
            compare(right, left, left)

    def test_prices_are_exact_and_lost_volume_is_reported(self):
        x = np.ones((4, 1, 6))
        y = x.copy()
        y[0, 0, 3] += 1e-10
        y[1, 0, 4] += 1e-15
        y[2, 0, 5] = 0
        y[3, 0] = np.nan
        s = summarize(x, y)
        self.assertEqual(s["common"], 3)
        self.assertEqual(s["ohlc_changed"], 1)
        self.assertEqual(s["volume_changed"], 1)
        self.assertEqual(s["missing_in_zip"], 1)


if __name__ == "__main__":
    unittest.main()
