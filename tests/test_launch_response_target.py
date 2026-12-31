"""The execution target must match the existing Book, including no fills."""

import unittest

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_response_target import HORIZON, observations, single
from research_launch_universe_book import Book

T = origin("2025-07-01")
NAMES = ("A-USDT", "B-USDT", "C-USDT")


def market():
    return np.tile([100.0, 100.0, 100.0, 100.0, 300.0, 30000.0], (HORIZON, 1))


def standard(x):
    b = Book("impulse", "guard", NAMES[:1], T, T + DAY)
    b.request(T, 0, 100.0, 50000.0)
    for j in range(DAY):
        row = x[j] if j < HORIZON else np.full(6, np.nan)
        b.advance(T + j, row[None, :])
    return b


class Targets(unittest.TestCase):
    def test_censoring_keeps_rows_without_trading_labels(self):
        path = np.stack([market()] * 3, axis=1)
        info = {
            "tick": np.full(3, T),
            "price": np.full(3, 100.0),
            "hour": np.full(3, 5e4),
            "asset": np.arange(3),
        }
        result = observations(T, info, path, T + 83)
        self.assertEqual(result["reason"].tolist(), ["censored"] * 3)
        self.assertTrue(np.isnan(result["net"]).all())
        self.assertTrue((result["fill"] == -1).all())
        result = observations(T, info, path, T + 84)
        self.assertEqual(result["reason"].tolist(), ["time"] * 3)
        self.assertTrue((result["net"] < 0).all())
        self.assertTrue((result["final"] == T + 74).all())
        self.assertRaises(ValueError, observations, T, info, path[:-1], T + 84)

    def test_one_virtual_fill_per_asset_and_shared_rounding(self):
        for case in (
            "time",
            "trail",
            "stop",
            "guard",
            "absent",
            "small",
            "partial",
            "limit",
        ):
            x = market()
            if case == "trail":
                x[2] = [111.0, 111.0, 111.0, 111.0, 300.0, 33300.0]
            if case == "stop":
                x[1] = [100.0, 102.0, 96.0, 96.0, 300.0, 30000.0]
            if case == "guard":
                x[0] = np.nan
            if case == "absent":
                x[1, 4:] = 0.0
            if case == "limit":
                x[1] = [101.0, 101.0, 101.0, 101.0, 300.0, 30300.0]
            if case == "small":
                x[1, 4:] = [1.0, 100.0]
            if case == "partial":
                x[73:, 4:] = [5.0, 500.0]
            r = single(T, 100.0, 5e4, x)
            b = standard(x)
            if case in {"absent", "small", "guard", "limit"}:
                self.assertEqual((r["reason"], r["final"], r["net"]), (case, 0, 0.0))
            else:
                self.assertEqual(r["reason"], case if case != "partial" else "time")
                self.assertEqual(
                    r["final"], T + 84 if case == "partial" else b.deals[0]["end"]
                )
                self.assertAlmostEqual(r["net"], b.summary()["net"] / 250, places=11)
                self.assertAlmostEqual(r["spent"], b.deals[0]["spent"], places=11)

    def test_decimal_exit_equality_is_recorded_without_rewriting_first_version(self):
        x = np.tile([10.0, 10.0, 10.0, 10.0, 5000.0, 50000.0], (HORIZON, 1))
        x[2] = [12.0, 12.0, 12.0, 12.0, 5000.0, 60000.0]
        x[3:] = [11.4, 11.4, 11.4, 11.4, 5000.0, 57000.0]
        before = single(T, 10.0, 5e4, x)
        self.assertEqual(before["reason"], "time")
        corrected = single(T, 10.0, 5e4, x, True)
        self.assertEqual((corrected["reason"], corrected["final"]), ("trail", T + 6))
        b = Book(
            "response", "agreement", NAMES[:1], T, T + DAY, decimal_thresholds=True
        )
        b.request(T, 0, 10.0, 5e4)
        for j in range(6):
            b.advance(T + j, x[j : j + 1])
        self.assertEqual(b.deals[0]["reason"], "trail")
        self.assertAlmostEqual(corrected["net"], b.deals[0]["pnl"] / 250)
        self.assertEqual(single(T, 10.0, 5e4, x), before)

    def test_training_payoff_is_not_clipped_in_raw_data(self):
        x = market()
        x[73] = [200.0, 200.0, 200.0, 200.0, 300.0, 60000.0]
        r = single(T, 100.0, 5e4, x)
        self.assertGreater(r["net"], 0.9)
        self.assertLessEqual(r["spent"], 250)
        self.assertAlmostEqual(single(T, 100.0, 2e4, x)["spent"], 200.0, places=5)

    def test_trigger_before_close_and_last_exit_opportunity(self):
        x = market()
        x[25] = [70.0, 70.0, 70.0, 70.0, 1000.0, 70000.0]
        x[26] = [1.0, 1.0, 1.0, 1.0, 300.0, 300.0]
        x[27:83] = np.nan
        r = single(T, 100.0, 5e4, x)
        self.assertEqual((r["final"], r["reason"]), (T + 84, "stop"))
        self.assertGreater(r["proceeds"], 240.0)
