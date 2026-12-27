import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import research_launch_context as ctx


class ExternalTest(unittest.TestCase):
    def test_no_future_or_forward_fill_through_holes(self):
        values = np.array([100.0, 102.0, np.nan, 1e7])
        times = np.array([0, 1, 2, 3, 6, 7, 8])
        clock = np.array([1, 2, 3, 7])
        np.testing.assert_equal(
            ctx.asof(times, clock, values, 1),
            [np.nan, 100, 102, np.nan, np.nan, 1e7, 1e7],
        )
        for broken in (clock[::-1], np.array([1, 2, 2, 7]), clock[1:]):
            with self.assertRaises(ValueError):
                ctx.asof(times, broken, values, 1)
        with self.assertRaises(ValueError):
            ctx.asof(times, clock, np.array([100, 102, np.inf, 5]), 1)

    def test_day_of_session_from_moscow_clock_and_etf_holidays(self):
        d = ctx.DAY
        dates = np.arange(12) * d - 10800
        x = np.repeat(np.arange(1, 13, dtype=float)[:, None], 2, 1)
        x[[1, 4], 0] = np.nan
        t = np.array([3 * d - 1, 3 * d, 4 * d, 9 * d - 1, 9 * d, 13 * d])
        rows = ctx.etf(t, dates, x)
        np.testing.assert_equal(rows["btc_last"], [np.nan, 1, 1, 6, 7, 11])
        np.testing.assert_equal(rows["btc_5"], [np.nan, np.nan, np.nan, np.nan, 21, 45])
        np.testing.assert_equal(rows["eth_5"], [np.nan, np.nan, np.nan, 20, 25, 45])
        np.testing.assert_equal(
            ctx.etf(t[:-1], dates[:7], x[:7])["btc_last"], rows["btc_last"][:-1]
        )
        # A day with no observation is different from a reported zero.
        x[1, 0] = 0
        self.assertEqual(ctx.etf(t, dates, x)["btc_last"][2], 0)

    def test_index_requires_hour_to_finish_plus_buffer(self):
        t = np.array([7199, 7200, 10799, 10800, 14400, 18000])
        quotes = np.array([[20.0, 33.0], [25.0, 38.0], [np.nan, np.nan]])
        z = ctx.dvol(t, 0, quotes)
        np.testing.assert_equal(z["btc_iv"], [np.nan, 20, 20, 25, np.nan, np.nan])
        np.testing.assert_equal(z["iv_spread"], [np.nan, 13, 13, 13, np.nan, np.nan])
        self.assertTrue(np.isnan(z["eth_iv_chg24"]).all())

    def test_network_cannot_see_future_revision_or_use_unreported_date(self):
        d = ctx.DAY
        # Day 8 is missing. The next day does not replace it.
        ts = np.delete(np.arange(12), 8) * d
        values = 1.0 + ts / d
        result = ctx.network(
            np.array([10 * d, 11 * d, 12 * d, 14 * d]), ts, values, "cap"
        )
        np.testing.assert_allclose(
            result["cap_7"], [7.0, np.nan, 10 / 3 - 1, 12 / 5 - 1], equal_nan=True
        )
        self.assertTrue(np.isnan(result["cap_1"][2]))

    def test_monthly_archive_identity_check(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "abc"
            p.write_bytes(b"ok")
            with self.assertRaisesRegex(ValueError, "digest"):
                ctx.pinned(p, "a" * 64, 10)
            with self.assertRaises(ValueError):
                ctx.pinned(p, "b" * 64, 1)

    def test_no_matching_derivative_mark_does_not_mean_zero_funding(self):
        t = np.array([24, 28, 32, 36], dtype=np.int64) * 3600
        stamps = np.array([23, 27, 31], dtype=np.int64) * 3600000
        rates = np.array([0.0, 0.2, 0.1])
        prices = np.array([100.0, np.nan, 99.0])
        refs = np.array([[102.0, 8.0], [101.0, 7.0], [1.0, 8.0], [100.0, 9.0]])
        market, assets = ctx.derivatives(
            t, ("ABCUSDT", "XYZUSDT"), refs, [("ABCUSDT", stamps, rates, prices)]
        )
        np.testing.assert_allclose(
            assets["rate"][:, 0], [0.0, np.nan, np.nan, 0.1], equal_nan=True
        )
        self.assertTrue(np.isnan(assets["rate"][:, 1]).all())
        np.testing.assert_equal(market["coverage"], [0.5, 0.0, 0.0, 0.5])
        self.assertTrue(np.isnan(market["negative"][1:3]).all())

    def test_sparse_asset_gathers_prior_observation_by_identity(self):
        asset = {"x": np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])}
        where = np.array([0, 1, 1, 2])
        ids = np.array([1, 0, 1, 0])
        result = ctx.gather(asset, where, ids, 1)
        np.testing.assert_equal(result[:, 0], [np.nan, 1.0, 10.0, 2.0])
        with self.assertRaises(ValueError):
            ctx.gather(asset, where, ids, -1)
        with self.assertRaises(ValueError):
            ctx.gather(asset, where, np.array([-1, 1, 0, 1]), 1)

    def test_common_snapshot_has_no_target_inputs(self):
        names = ("BTCUSDT", "ALTUSDT", "ETHUSDT")
        x = np.zeros((3, len(ctx.COLUMNS)))
        x[:, ctx.COLUMNS.index("r4h")] = [0.031, -0.02, -0.01]
        x[:, ctx.COLUMNS.index("flow_1h")] = [0.2, 0.3, 0.1]
        a = ctx.spot(x, np.arange(3), names, 0)
        self.assertAlmostEqual(a["median_r4h"], -0.01)
        self.assertEqual(a["btc_r4h"], 0.031)
        self.assertAlmostEqual(a["breadth"], 1 / 3)
        self.assertAlmostEqual(a["median_flow"], 0.2)
        b = ctx.spot(x[1:], np.array([1, 2]), names, 0)
        self.assertTrue(np.isnan(b["btc_r4h"]))
        self.assertAlmostEqual(b["eth_r4h"], -0.01)

    def test_lag_preserves_previously_observed_universe(self):
        block = {"sentiment": np.arange(4.0)}
        rows = ctx.shift(block, 2)
        np.testing.assert_equal(rows["sentiment"], [np.nan, np.nan, 0.0, 1.0])
        with self.assertRaises(ValueError):
            ctx.shift(block, -1)

    def test_feature_shape_and_finite_guards(self):
        with self.assertRaises(ValueError):
            ctx.stack({"x": np.ones(20)}, (20, 1))
        with self.assertRaises(ValueError):
            ctx.stack({"x": np.array([1.0, np.inf])}, (2,))
        with self.assertRaises(ValueError):
            ctx.stack({}, (5,))
        self.assertEqual(ctx.stack({"b": np.array([1.0, np.nan])}, (2,)).shape, (2, 1))
