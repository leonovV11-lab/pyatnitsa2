"""Reconstruction without the forecast training or calibration functions."""

import unittest
from datetime import datetime

import numpy as np

from research_launch_barrier_verify import check_predictions, intervals, lagged, shifts
from research_launch_day_source import DAY, origin


class Check(unittest.TestCase):
    def test_labels_close_before_validation_and_public_forecast(self):
        t = origin("2026-11-01")
        fit, cal = intervals(t)
        self.assertEqual((fit[1] + 144, cal[1] + 144), (cal[0], t))
        self.assertEqual((cal[1] - cal[0], fit[1] - fit[0]), (4 * DAY, 19 * DAY + 144))

    def test_rate_visibility_exactly_after_three_full_days(self):
        t = int(datetime.fromisoformat("2026-11-01T00:00:00+08:00").timestamp()) // 300
        data = [
            ("ABC", (t - i * DAY + q * 12) * 300000, i * 0.0001)
            for i in range(1, 9)
            for q in (0, 8, 16)
        ]
        rows = np.array([t - 1, t, t, t + DAY])
        z = lagged(data, ("ABC", "XYZ"), rows, np.array([0, 0, 1, 0]))
        np.testing.assert_allclose(
            z,
            [[15.0, 54.0, -4.5], [12.0, 45.0, -4.5], [np.nan] * 3, [9.0, 36.0, -4.5]],
            equal_nan=True,
        )
        q = lagged(data[1:], ("ABC", "XYZ"), rows, np.array([0, 0, 1, 0]))
        np.testing.assert_array_equal(q, z)
        self.assertRaises(
            ValueError,
            lagged,
            data + data[:1],
            ("ABC", "XYZ"),
            rows,
            np.zeros(4, dtype=int),
        )

    def test_unfilled_first_choice_cannot_be_replaced_in_calibration(self):
        t = np.array([0, 0, 6, 6, 12, 12])
        fill = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        event = np.array([np.nan, 1.0, -1.0, 0.0, 1.0, -1.0])
        net = np.array([0.0, 0.75, -0.01, 0.03, 0.05, -0.1])
        h = np.array([0.8, 0.7, 0.5, 0.4, 0.4, 0.2])
        estimated = shifts(t, fill, event, net, np.full(6, 0.5), h)
        if estimated is None:
            self.fail("known calibration does not have both classes")
        v, counts = estimated
        np.testing.assert_allclose(v, [1 / 3, 0.05, 0.05, -0.01, 1.0, 0.0])
        self.assertEqual(counts, {"cal_top": 3, "cal_bought": 2, "cal_hit": 1})
        self.assertIsNone(
            shifts(t[:4], fill[:4], event[:4], net[:4], np.full(4, 0.5), h[:4])
        )

    def test_changed_probability_rejected_even_for_unselected_row(self):
        scores = {"p_hit": np.array([0.2, np.nan, 0.3]), "rank": np.array([0, 0, 1])}
        same = {k: v.copy() for k, v in scores.items()}
        self.assertEqual(check_predictions(scores, same), 0.0)
        same["p_hit"][0] += 0.001
        self.assertRaises(ValueError, check_predictions, scores, same)
        self.assertRaises(
            ValueError, check_predictions, scores, {"rank": np.array([0, 0, 1])}
        )
