"""Hand-ranked V7 markets and independent simulated fills."""

import math
import unittest

import numpy as np

from research_launch_check_paths import reference
from research_launch_check_rotation import attempt, decision


def market(n=30):
    features = np.zeros((n, 35))
    features[:, [2, 3, 4, 6]] = [0.004, 0.01, 0.002, -0.01]
    eligible = np.ones(n, bool)
    asset = np.arange(1, 2 * n, 2)
    names = [f"A{i:04}USDT" for i in range(2 * n)]
    names[-1] = "BTCUSDT"
    history = {
        k: np.full(n, price)
        for k, price in ((0, 103.0), (24, 102.0), (72, 100.0), (144, 98.0))
    }
    return features, eligible, asset, tuple(names), history


def bars(price=100.0):
    x = np.ones((876, 9))
    x[:, :4] = price
    return x


class RankingTest(unittest.TestCase):
    def test_exact_ties_use_name_and_local_indices(self):
        f, ok, ids, names, h = market()
        ids[[0, 5]] = ids[[5, 0]]
        self.assertEqual(
            decision(f, ok, ids, names, h),
            {"full": 5, "unfiltered": 5, "pool": list(range(30))},
        )

    def test_each_factor_can_win_but_cannot_hide_a_bottom_rank(self):
        for j in range(4):
            f, ok, ids, names, h = market()
            if j == 0:
                f[7, 4] = 0.001
            elif j == 1:
                f[7, 6] = 0
            else:
                h[72 if j == 2 else 144][7] = 90
            self.assertEqual(decision(f, ok, ids, names, h)["full"], 7)
        f[7, 4] = 0.001
        h[72][7] = 90
        f[7, 6] = -0.03
        r = decision(f, ok, ids, names, h)
        self.assertEqual(r["full"], 0)
        self.assertEqual(r["pool"], list(range(30)))

    def test_equal_composite_with_different_individual_ranks(self):
        f, ok, ids, names, h = market()
        f[3:5, 4] = [0.001, 0.0012]
        f[3:5, 6] = [-0.005, 0]
        h[72][3:5] = [95, 96]
        h[144][3:5] = [95, 94]
        # Both have two ranks of 30 and two of 29.
        self.assertEqual(decision(f, ok, ids, names, h)["full"], 3)
        ids[[3, 4]] = ids[[4, 3]]
        self.assertEqual(decision(f, ok, ids, names, h)["full"], 4)

    def test_both_gains_strictly_positive_and_20_candidates_required(self):
        f, ok, ids, names, h = market()
        ok[24:] = False
        f[0, 4] = 0.00099999
        h[24][1], h[72][2], h[144][3] = math.nan, 0, math.inf
        self.assertEqual(decision(f, ok, ids, names, h)["pool"], list(range(4, 24)))
        ok[4] = False
        self.assertEqual(decision(f, ok, ids, names, h)["unfiltered"], -1)
        ok[4] = True
        for key in (72, 144):
            original = h[key]
            h[key] = h[24].copy()
            self.assertEqual(
                decision(f, ok, ids, names, h),
                {"full": -1, "unfiltered": -1, "pool": []},
            )
            h[key] = original

    def test_others_include_non_candidates_but_exclude_self(self):
        f, ok, ids, names, h = market()
        ok[20:] = False
        f[15:, 2] = -0.003
        f[0, 6] = 0
        # The 19 tied high gaps have mean rank 10, exactly the cutoff.
        self.assertEqual(
            decision(f, ok, ids, names, h),
            {"unfiltered": 0, "full": 15, "pool": list(range(15, 20))},
        )

    def test_even_peer_median_uses_both_middle_returns(self):
        f, ok, ids, names, h = market(31)
        f[:15, 3], f[15:, 3] = 0.003, -0.003
        self.assertEqual(decision(f, ok, ids, names, h)["full"], -1)
        f[15, 3] = -0.002
        r = decision(f, ok, ids, names, h)
        self.assertEqual(r["full"], 16)
        self.assertEqual(r["pool"], list(range(16, 31)))

    def test_no_market_or_btc_condition_on_unfiltered_control(self):
        expected = {"full": -1, "unfiltered": 0, "pool": []}
        self.assertEqual(decision(*market(29)), expected)
        f, ok, ids, names, h = market()
        self.assertEqual(decision(f, ok, ids, names[:-1] + ("ZUSDT",), h), expected)
        for value in (98, math.nan, 0):
            h[0][-1] = value
            self.assertEqual(decision(f, ok, ids, names, h), expected)

    def test_malformed_inputs(self):
        f, ok, ids, names, h = market()
        with self.assertRaises(ValueError):
            decision(f[:, :-1], ok, ids, names, h)
        with self.assertRaises(ValueError):
            decision(f, ok, ids, names, {0: h[0]})


class AttemptTest(unittest.TestCase):
    def test_short_horizon_and_warning_share_v6_clock(self):
        x = bars()
        x[11, 3], x[24, 3] = 101, 104
        x[400, 3] = 97
        x[402, 0] = 91
        self.assertEqual(attempt(x, 100, 1, short=True), reference(x, 100))
        r = attempt(x, 100, 1)
        self.assertEqual((r["early"], r["lead"], r["hit"]), (True, 60, 125))
        self.assertEqual((r["exit"], r["why"], r["out_price"]), (402, 2, 91))
        self.assertAlmostEqual(r["net"], 0.91 * 0.9985 * 0.998 / 1.0015 / 1.002 - 1)

    def test_fill_basis_trail_and_stop_priority(self):
        x = bars()
        x[1, 0] = 99.5
        x[1, 3] = 99.5 * 1.06
        x[2, 3] = x[1, 3] * 0.975
        self.assertEqual(attempt(x, 100, 1)["exit"], 4)
        x[2, 3] = 110
        x[3, 3] = 107.25
        r = attempt(x, 100, 1)
        self.assertEqual((r["why"], r["exit"]), (3, 5))
        x[3, 3] = 99.5 * 0.97
        self.assertEqual(attempt(x, 100, 1)["why"], 2)

    def test_final_bar_delay_retry_and_writeoff(self):
        x = bars()
        x[870:875, 0] = np.nan
        x[875, 0] = 104
        r = attempt(x, 100, 3)
        self.assertEqual((r["why"], r["exit"]), (4, 875))
        self.assertAlmostEqual(r["net"], 1.04 * 0.996 * 0.997 / 1.004 / 1.003 - 1)
        x[866, 3] = np.nan
        self.assertEqual(attempt(x, 100, 3)["why"], 5)
        x[875, 6] = 0
        r = attempt(x, 100, 3)
        self.assertEqual((r["why"], r["exit"], r["net"]), (6, 876, -1))

    def test_entry_miss_and_decimal_edges(self):
        x = bars(0.01)
        x[1, 0] = 0.010051
        x[11, 3] = 0.0104
        r = attempt(x, 0.01, 1)
        self.assertTrue(r["early"])
        self.assertEqual((r["why"], r["entry"], r["exit"], r["net"]), (1, -1, -1, 0))
        x[1, 4] = 0
        self.assertEqual(attempt(x, 0.01, 1)["why"], 0)
        x[3, 3] = 0.01 * (0.97 + 1e-14)
        self.assertEqual(attempt(x, 0.01, 3)["why"], 2)
        x[3, 3] = np.nextafter(x[3, 3], math.inf)
        self.assertEqual(attempt(x, 0.01, 3)["why"], 4)

    def test_invalid_horizon_reference_and_lag(self):
        x = bars()
        for data, ref, lag in ((x[:-1], 100, 3), (x, 0, 1), (x, 100, 2)):
            with self.assertRaises(ValueError):
                attempt(data, ref, lag)
