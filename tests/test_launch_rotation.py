import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import research_launch_rotation as s
from research_launch_panel import WEEK
from research_launch_paths import LIMIT, STOP, TRAIL, paths


def signal(n=40):
    i = np.arange(n)
    names = tuple(["BTCUSDT"] + [f"X{k}USDT" for k in range(1, n)])
    f = np.zeros((n, 35))
    f[:, 2:4] = 0.003
    f[:, 4] = 0.01 - i * 0.0001
    f[:, 6] = -0.02 + i * 0.0001
    earlier = np.full(n, 100.0)
    p = {0: np.full(n, 105.0), 24: 101.0 + 0.1 * i, 72: earlier, 144: earlier}
    return f, np.ones(n, bool), i, names, p


class EarlyRotationTest(unittest.TestCase):
    def test_longer_holding_changes_no_entry_prices(self):
        x = np.full((876, 3, 9), 100.0)
        ref = np.full(3, 100.0)
        x[300, 0, 3] = 106
        x[301, 0, 3] = 103.35
        x[400, 1, 3] = 97
        x[402, 1, 0] = 95
        y = paths(x, ref, long_hold=True)
        np.testing.assert_array_equal(y["why"], [TRAIL, STOP, LIMIT])
        np.testing.assert_array_equal(y["exit"], [303, 402, 866])
        np.testing.assert_array_equal(y["entry"], paths(x, ref)["entry"])
        np.testing.assert_array_equal(paths(x, ref)["exit"], [290] * 3)
        with self.assertRaises(ValueError):
            paths(x[:400], ref, long_hold=True)

    def test_market_and_ticker_are_two_distinct_filters(self):
        f, e, i, n, p = signal()
        result = s.choose(f, e, i, n, p)
        self.assertEqual(result["full"], 39)
        self.assertEqual(result["unfiltered"], 39)
        self.assertEqual(result["pool"], i.tolist())
        f[:25, 2] = -0.01
        self.assertEqual(s.choose(f, e, i, n, p)["full"], -1)
        self.assertEqual(s.choose(f, e, i, n, p)["unfiltered"], 39)
        f[:, 2] = 0.003
        p[144][0] = 110
        self.assertEqual(s.choose(f, e, i, n, p)["full"], -1)

    def test_rank_ties_and_direction(self):
        f, e, i, n, p = signal()
        p[24][:] = 110
        f[:, 4] = 0.002
        f[:, 6] = -0.01
        self.assertEqual(s.choose(f, e, i, n, p)["full"], 0)
        e[0] = False
        self.assertEqual(
            s.choose(f, e, i, n, p)["full"], min(range(1, len(n)), key=n.__getitem__)
        )
        p[72][:] = 120
        self.assertEqual(s.choose(f, e, i, n, p)["full"], -1)
        self.assertEqual(s.choose(*signal(19))["unfiltered"], -1)
        self.assertEqual(s.choose(*signal(29))["full"], -1)
        self.assertEqual(s.choose(*signal(29))["unfiltered"], 28)

    def test_own_change_does_not_turn_median_positive(self):
        f, e, i, n, p = signal(31)
        f[:15, 2] = -0.01
        f[15:, 2] = 0.01
        self.assertEqual(s.choose(f, e, i, n, p)["full"], -1)
        self.assertEqual(s.choose(f, e, i, n, p)["unfiltered"], 30)
        f[0, 2] = 1e-4
        self.assertEqual(s.choose(f, e, i, n, p)["full"], 30)

    def test_previous_prices_cross_week_and_ignore_future(self):
        data = np.arange(WEEK * 2, dtype=float).reshape(-1, 1)
        prev = {"marks": data[:WEEK], "ids": np.array([1])}
        now = {"marks": data[WEEK:], "ids": np.array([1])}
        sample = s.clock(prev, now, 2)
        self.assertEqual(sample[0, 1], WEEK - 1)
        self.assertEqual(sample[-6, 1], WEEK - 1 - 288)
        self.assertTrue(np.isnan(sample[:, 0]).all())
        self.assertEqual(sample[41, 1], WEEK * 2 - 49)

    def test_prior_is_purged_and_has_minimum_count(self):
        source = {w: [(w > 2, 0.02 if w > 2 else -0.01)] * 3 for w in range(-1, 15)}
        a = s.prior(source, 12)
        self.assertEqual(a["samples"], 36)
        source[11] = [(True, 100.0)] * 300
        self.assertEqual(a, s.prior(source, 12))
        self.assertAlmostEqual(a["p_positive"], 8 / 12)
        source[-1] = source[0] = source[1] = []
        self.assertIsNone(s.prior(source, 12)["p_positive"])

    def test_full_rolling_book_on_artificial_quotes(self):
        f, e, i, n, p = signal()
        panel = {
            "features": f,
            "eligible": e,
            "asset": i,
            "names": n,
            "tick": np.zeros(len(i), int),
            "turnover": np.full(len(i), 500000.0),
            "reference": p[0],
        }
        marks = {"ids": i, "marks": np.tile(p[0], (WEEK, 1))}
        marks["marks"][-1 - 1728, :] = p[144]
        marks["marks"][-1 - 864, :] = p[72]
        marks["marks"][-1 - 288, :] = p[24]
        prices = np.full((876, 9), 105.0)
        prices[400:, 0:4] = 108.0
        with (
            TemporaryDirectory() as d,
            patch.object(s, "load_week", return_value=panel),
            patch.object(s, "mark_data", return_value=marks),
            patch.object(s, "Quotes") as q,
        ):
            q.return_value.future.return_value = prices
            root = Path(d)
            result = s.run(root, root, root, 0, 1)
            self.assertEqual(result["accounts"]["leader"]["trades"], 1)
            self.assertGreater(result["accounts"]["leader"]["final"], 1000)
            self.assertLess(result["accounts"]["short_exit"]["final"], 1000)
            self.assertLess(
                result["accounts"]["stress"]["final"],
                result["accounts"]["leader"]["final"],
            )
