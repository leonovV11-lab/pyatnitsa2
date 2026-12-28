"""Synthetic decision clocks and executable outcomes for the V12 scalar check."""

import unittest

import numpy as np

from research_launch_check_horizon import attempt, clock_features


def market(day=4):
    return np.full((1968 - day * 288 + 9, 9), 100.0)


class HistoricalFeatures(unittest.TestCase):
    def setUp(self):
        self.x = np.full((2016, 3, 9), np.nan)
        self.x[0, :, 3] = 100, 100, 100
        self.x[-289, :, 3] = 90, 120, 110
        self.x[-49, :, 3] = 108, 108, 165

    def test_only_three_completed_closes_in_current_group(self):
        self.x.setflags(write=False)
        np.testing.assert_allclose(clock_features(self.x, 1), [0.2, -0.1, 0.1, -0.3])
        np.testing.assert_allclose(
            clock_features(self.x[:, :2], 0), [-0.1, 0.2, -0.15, 0.15]
        )
        np.testing.assert_allclose(clock_features(self.x[:, 2:], 0), [0.1, 0.5, 0, 0])

    def test_no_replacement_or_silent_exclusion(self):
        for bar, value in ((0, np.nan), (-289, 0), (-49, np.inf)):
            x = self.x.copy()
            x[bar, 2, 3] = value
            with self.assertRaises(ValueError):
                clock_features(x, 0)
        for x, idx in (
            (self.x, -1),
            (self.x, 3),
            (self.x[:-1], 1),
            (self.x[:, :, :8], 0),
        ):
            with self.assertRaises(ValueError):
                clock_features(x, idx)


class WeeklyExecution(unittest.TestCase):
    def test_same_sunday_for_every_decision_and_both_lags(self):
        for day in range(5):
            for lag, buy, sell in (
                (1, 1.002 * 1.0015, 0.998 * 0.9985),
                (3, 1.004 * 1.003, 0.996 * 0.997),
            ):
                with self.subTest(day=day, lag=lag):
                    x = market(day)
                    end = 1968 - day * 288
                    x[:lag, 3] = np.nan
                    x[1:lag, 0] = 120
                    x[end:, 3] = 0
                    x[end + lag, 0] = 113
                    x.setflags(write=False)
                    self.assertEqual(
                        attempt(x, 100, lag),
                        {
                            "entry": lag,
                            "exit": end + lag,
                            "in_price": 100,
                            "out_price": 113,
                            "why": 4,
                            "net": 113 * sell / (100 * buy) - 1,
                        },
                    )

    def test_last_completed_close_takes_priority_over_time(self):
        for close, why in ((0, 5), (np.nan, 5), (97.5, 2), (101.5, 3)):
            x = market()
            x[-11, 3] = 103
            x[-10, 3] = close
            got = attempt(x, 100, trailing=True)
            self.assertEqual((got["why"], got["exit"]), (why, len(x) - 8))

    def test_fill_open_and_close_define_stop_not_reference(self):
        x = market()
        x[3, 0] = 100.5
        x[3, 3] = 100.5 * 0.975
        x[4:7, 0] = 90
        x[7, 0] = 83
        got = attempt(x, 100, 3)
        self.assertEqual((got["why"], got["exit"], got["out_price"]), (2, 7, 83))
        self.assertAlmostEqual(
            got["net"], 83 * 0.996 * 0.997 / (100.5 * 1.004 * 1.003) - 1
        )

    def test_no_price_protection_or_daily_timeout(self):
        x = market()
        x[:, 1] = 120
        x[1, 3] = 101.5
        x[9, 3] = 102.99
        x[480, 3] = 97
        for trailing in (False, True):
            got = attempt(x, 100, trailing=trailing)
            self.assertEqual((got["why"], got["exit"]), (2, 482))

    def test_trailing_uses_only_running_best_close(self):
        x = market()
        x[2:6, 3] = 103, 106, 105, 106 * 0.9875
        x[7, 0] = 99
        x[8, 3] = 140
        self.assertEqual(attempt(x, 100)["why"], 4)
        got = attempt(x, 100, trailing=True)
        self.assertEqual((got["exit"], got["why"], got["out_price"]), (7, 3, 99))

    def test_inactive_or_outside_entry_does_not_retry(self):
        for field, bad, reason in (
            (0, 100.5001, 1),
            (0, 99.4999, 1),
            (0, np.nan, 0),
            (4, 0, 0),
            (5, 0, 0),
            (6, 0, 0),
        ):
            x = market()
            x[1, field] = bad
            self.assertEqual(
                attempt(x, 100),
                {
                    "entry": -1,
                    "exit": -1,
                    "in_price": 0,
                    "out_price": 0,
                    "why": reason,
                    "net": 0,
                },
            )
        x = market()
        x[1, 0] = 99.5
        self.assertEqual(attempt(x, 100)["entry"], 1)

    def test_gap_and_six_openings(self):
        x = market()
        x[19, 3] = np.nan
        x[21:26, 6] = 0
        got = attempt(x, 100)
        self.assertEqual((got["exit"], got["why"]), (26, 5))
        x[26, 0] = np.nan
        lost = attempt(x, 100)
        self.assertEqual((lost["exit"], lost["why"], lost["net"]), (27, 6, -1))

    def test_relative_tolerance_on_small_quotes(self):
        x = market() * 0.0007
        paid = x[1, 0]
        x[1, 3] = paid * (0.975 + 2e-14)
        x[2, 3] = paid * (0.975 + 1e-14)
        self.assertEqual(attempt(x, paid)["exit"], 4)
        peak = paid * (1.03 - 1e-14)
        x[1, 3] = peak
        x[2, 3] = peak * (0.9875 + 2e-14)
        x[3, 3] = peak * (0.9875 + 1e-14)
        got = attempt(x, paid, trailing=True)
        self.assertEqual((got["why"], got["exit"]), (3, 5))

    def test_sunday_stress_writeoff_known_at_end_of_final_bar(self):
        x = market(0)
        x[-6:, 5] = 0
        got = attempt(x, 100, 3)
        self.assertEqual(
            (got["exit"], got["why"], got["out_price"], got["net"]), (len(x), 6, 0, -1)
        )

    def test_reject_misaligned_windows_and_invalid_parameters(self):
        x = market()
        for bars, ref, lag in (
            (x[:-1], 100, 1),
            (x[:, :8], 100, 1),
            (market(5), 100, 1),
            (x, 0, 1),
            (x, np.nan, 3),
            (x, 100, 2),
        ):
            with self.assertRaises(ValueError):
                attempt(bars, ref, lag)
