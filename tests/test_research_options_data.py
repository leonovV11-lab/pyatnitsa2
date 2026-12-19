"""Inputs for the weekly volatility experiment are historical, identified and causal."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_experts_data import Market
from research_options_data import (
    DAY,
    HOUR,
    NAMES,
    START,
    WARM,
    Bitget,
    Surface,
    asof,
    benchmark,
    load_index,
    load_spot,
    sample,
    save,
)
from research_spot_portfolio import midnight


def market(n=10, weeks=30, venue="binance", first=START):
    names = tuple(sorted(["BTC", "ETH", "LTC", *(f"T{i}" for i in range(n - 3))]))
    k = weeks * 7 + WARM
    rng = np.random.default_rng(44)
    c = np.exp(np.cumsum(rng.normal(0.001, 0.022, (k, n)), axis=0)) * 100
    z = np.full(c.shape, np.nan)
    volume = rng.uniform(3.2e6, 9e6, c.shape)
    x = np.stack((c, c, c, c * 1.01, c * 0.99, c, volume, c, z), axis=-1)
    return (Bitget if venue == "bitget" else Market)(venue, first, names, x)


def surface(m):
    n = (m.days + 10) * 24
    return Surface(
        m.first - 10 * DAY,
        np.column_stack((30 + np.arange(n) / 100, 65 + np.arange(n) / 100)),
    )


class DataTest(unittest.TestCase):
    def test_surface_lag_and_missing_close_are_exact(self):
        p = market()
        v = surface(p)
        now = asof(v, p.first, 0)
        np.testing.assert_array_equal(now[0], v.x[238])
        np.testing.assert_array_equal(now[1], v.x[238 - 168])
        np.testing.assert_array_equal(asof(v, p.first, 24)[0], v.x[214])
        x = v.x.copy()
        x[239:] = 900
        np.testing.assert_array_equal(asof(replace(v, x=x), p.first, 0), now)
        x = x.copy()
        x[238, 0] = np.nan
        self.assertTrue(np.isnan(asof(replace(v, x=x), p.first, 0)[0, 0]))
        for at, lag in [
            (p.first, -1),
            (v.first, 0),
            (p.first + 1, 0),
            (p.first + 70 * DAY, 3),
            (p.first + 500 * DAY, 0),
        ]:
            with self.assertRaises(ValueError):
                asof(v, at, lag)

    def test_bad_values_and_invalid_venue(self):
        m = market(venue="bitget")
        for field in (
            {"venue": "binance"},
            {"first": m.first + 1},
            {"names": tuple(reversed(m.names))},
            {"x": m.x[:, :-1]},
            {"x": m.x[:-1]},
        ):
            with self.assertRaises(ValueError):
                replace(m, **field)
        for i, value in (
            (0, -1),
            (1, np.inf),
            (3, 0.01),
            (4, 1e6),
            (6, np.nan),
            (7, 0.1),
            (8, 200),
        ):
            z = m.x.copy()
            z[0, 0, i] = value
            with self.assertRaises(ValueError):
                replace(m, x=z)
        v = surface(m)
        for data in (
            np.zeros_like(v.x),
            np.full_like(v.x, np.inf),
            v.x[:, 0],
            v.x.astype("f4"),
        ):
            with self.assertRaises(ValueError):
                replace(v, x=data)
        self.assertFalse(v.x.flags.writeable)
        self.assertFalse(m.x.flags.writeable)

    def test_hash_and_identity_lock_on_offline_panels(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            p = market(n=20, weeks=154, venue="bitget")
            p = replace(p, names=NAMES)
            v = Surface(midnight("2021-08-01"), np.full((48000, 2), 60.0))
            save(root, "index", {"first": v.first, "x": v.x}, {})
            save(root, "bitget", {"names": p.names, "first": p.first, "x": p.x}, {})
            self.assertEqual(load_spot(root).names, NAMES)
            np.testing.assert_array_equal(load_index(root).x, v.x)
            with self.assertRaises(FileExistsError):
                save(root, "bitget", {"x": p.x}, {})
            with self.assertRaises(ValueError):
                save(root, "unknown", {}, {})
            f = root / "bitget.npz"
            f.write_bytes(f.read_bytes() + b"0")
            with self.assertRaises(ValueError):
                load_spot(root)
            with self.assertRaises(ValueError):
                sample(root, "made_up")
            with self.assertRaises(ValueError):
                benchmark(root, 0)

    def test_weekly_dates_and_limits(self):
        self.assertEqual(START, midnight("2024-01-01"))
        self.assertEqual(START % HOUR, 0)
        self.assertEqual(len(NAMES), 20)
        self.assertIn("MATIC", NAMES)
        self.assertIn("LOOM", NAMES)
