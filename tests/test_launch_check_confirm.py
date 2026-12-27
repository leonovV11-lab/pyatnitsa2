"""Synthetic examples for the independent 30-minute warning check."""

import unittest

import numpy as np

from research_launch_check_confirm import choose, reference


def market(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    data = np.full((12, n, 9), np.nan)
    data[:, :, 3] = 1.0
    data[:, :, 5] = 100.0
    data[:6, :, 8] = 40.0
    data[6:, :, 8] = 60.0
    return data, np.ones(n)


class HalfHourTest(unittest.TestCase):
    def test_minimum_counts_all_liquid_even_if_they_cannot_confirm(self):
        data, ref = market(31)
        data[-1, :2, 3] = 1.004
        data[:6, 1:30, 5] = np.nan
        data[6, 30, 8] = np.nan
        valid, confirmed, median = reference(data, ref)
        self.assertEqual(valid.dtype, np.bool_)
        self.assertEqual(confirmed.dtype, np.bool_)
        np.testing.assert_array_equal(valid, [True] * 30 + [False])
        self.assertEqual(median, 0.0)
        self.assertEqual(np.flatnonzero(confirmed).tolist(), [0])
        data[11, 29, 3] = 0.0
        valid, confirmed, median = reference(data, ref)
        self.assertEqual(valid.sum(), 29)
        self.assertTrue(np.isnan(median))
        self.assertFalse(confirmed.any())

    def test_even_median_is_return_against_each_warning_price(self):
        data, ref = market(30)
        ref[:] = np.arange(1, 31)
        data[:, :, 3] = ref
        data[-1, :15, 3] *= 1.002
        data[-1, 15:, 3] *= 1.006
        data.setflags(write=False)
        ref.setflags(write=False)
        valid, confirmed, median = reference(data, ref)
        self.assertTrue(valid.all())
        self.assertAlmostEqual(median, 0.004, places=14)
        np.testing.assert_array_equal(confirmed, np.arange(30) >= 15)

    def test_closing_prices_only_in_the_new_half_hour_and_strict_limits(self):
        data, ref = market()
        data[-1, :9, 3] = 1.003
        data[6, :3, 3] = [0.975, 0.975 + 5e-15, 0.975 + 2e-14]
        data[10, 3:6, 3] = [1.01, 1.01 - 5e-15, 1.01 - 2e-14]
        data[0, 6, 3] = 0.95
        data[6:, 6, 1] = 1.5
        data[6:, 6, 2] = 0.5
        data[-1, 7:9, 3] = [1.01, 1.01 - 2e-14]
        valid, confirmed, _ = reference(data, ref)
        self.assertTrue(valid.all())
        self.assertEqual(np.flatnonzero(confirmed).tolist(), [2, 5, 6, 8])

    def test_price_must_exceed_zero_and_positive_median_by_tolerance(self):
        for center in (0.997, 1.003):
            data, ref = market(31)
            data[-1, :, 3] = center
            boundary = max(1.0, center)
            data[-1, :3, 3] = [boundary, boundary + 5e-15, boundary + 2e-14]
            _, confirmed, median = reference(data, ref)
            self.assertAlmostEqual(median, center - 1.0)
            self.assertEqual(np.flatnonzero(confirmed).tolist(), [2])

    def test_volume_weighted_shares_and_strict_limits(self):
        data, ref = market()
        data[-1, :9, 3] = 1.003
        for j, baseline in enumerate((0.5, 0.6)):
            i = 3 * j
            if j:
                data[:6, i : i + 3, 8] = 60.0
            data[6:, i : i + 3, 8] = 100 * (baseline + np.array([0, 5e-15, 2e-14]))
        data[6:, 6:8, 5] = np.array([95, 1, 1, 1, 1, 1])[:, None]
        data[6:, 6, 8] = [50, 1, 0, 0, 0, 0]
        data[6:, 7, 8] = [40, 1, 1, 1, 1, 1]
        data[:6, 8, 5] = [95, 1, 1, 1, 1, 1]
        data[:6, 8, 8] = [70, 0, 0, 0, 0, 0]
        _, confirmed, _ = reference(data, ref)
        self.assertEqual(np.flatnonzero(confirmed).tolist(), [2, 5, 6])

    def test_bad_rows_affect_the_correct_window_only(self):
        bad = (
            (3, np.nan),
            (3, 0.0),
            (3, -1.0),
            (3, np.inf),
            (5, np.nan),
            (5, -1.0),
            (5, np.inf),
            (8, np.nan),
            (8, -1.0),
            (8, np.inf),
            (8, 101.0),
        )
        for start in (0, 6):
            data, ref = market(61)
            data[-1, : len(bad) + 2, 3] = 1.004
            for i, (col, value) in enumerate(bad):
                data[start + i % 5, i, col] = value
            for col in (5, 8):
                data[start : start + 6, len(bad), col] = 0
                data[start, len(bad) + 1, col] = 0
            valid, confirmed, median = reference(data, ref)
            self.assertEqual(valid.sum(), 61 if start == 0 else 61 - len(bad) - 1)
            self.assertEqual(median, 0.0)
            self.assertEqual(np.flatnonzero(confirmed).tolist(), [len(bad) + 1])

    def test_exact_shape_no_future_rows(self):
        data, ref = market()
        for changed in (data[:-1], np.concatenate([data, data[:1]]), data[:, :, :-1]):
            with self.assertRaises(ValueError):
                reference(changed, ref)
        with self.assertRaises(ValueError):
            reference(data, ref[:, None])
        valid, confirmed, median = reference(*market(0))
        self.assertEqual(valid.size + confirmed.size, 0)
        self.assertTrue(np.isnan(median))


class SelectionTest(unittest.TestCase):
    def test_rank_by_name_skip_delayed_leader_without_backfilling(self):
        names = tuple(f"P{i:02}USDT" for i in reversed(range(22)))
        eligible = np.ones(22, dtype=bool)
        eligible[21] = False
        p = np.full(22, 0.5)
        p[21] = np.nan
        valid = np.ones(22, dtype=bool)
        valid[20] = False
        confirmed = valid.copy()
        self.assertEqual(
            choose(names, eligible, p, valid, confirmed),
            {
                "watch": [20, 19, 18],
                "immediate": [20, 19],
                "delay": [19],
                "confirm": [19, 18],
            },
        )
        confirmed[18:20] = False
        self.assertEqual(choose(names, eligible, p, valid, confirmed)["confirm"], [])

    def test_decile_counts_eligible_only_and_confirmation_is_capped(self):
        names = tuple(f"P{i:02}USDT" for i in range(42))
        eligible = np.arange(42) < 40
        p = np.where(eligible, np.arange(42) / 42.0, np.nan)
        self.assertEqual(
            choose(names, eligible, p, eligible, eligible),
            {
                "watch": [39, 38, 37, 36],
                "immediate": [39, 38],
                "delay": [39, 38],
                "confirm": [39, 38],
            },
        )

    def test_small_universe_and_no_eligible_candidates(self):
        names = ("ZUSDT", "AUSDT", "BUSDT")
        yes = np.ones(3, dtype=bool)
        p = np.array([0.9, 0.7, 0.8])
        self.assertEqual(
            choose(names, yes, p, yes, yes),
            {"watch": [0], "immediate": [0], "delay": [0], "confirm": [0]},
        )
        self.assertEqual(
            choose(names, ~yes, p * np.nan, yes, yes),
            {"watch": [], "immediate": [], "delay": [], "confirm": []},
        )

    def test_controls_cannot_leave_the_decile_at_ten_candidates(self):
        names = tuple(f"P{i:02}USDT" for i in range(11))
        yes = np.ones(11, dtype=bool)
        for count in (10, 11):
            eligible = np.arange(11) < count
            p = np.where(eligible, 0.8, np.nan)
            picks = choose(names, eligible, p, yes, yes)
            for key in ("watch", "immediate", "delay", "confirm"):
                self.assertEqual(picks[key], [0] if count == 10 else [0, 1])
