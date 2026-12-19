"""Only closed archived spot observations are features. Interrupted trading remains visible."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from research_breadth_data import HISTORY, WEEK, Frame, aggregate, read, reserved, save
from research_spot_portfolio import midnight


def fixture(weeks=4, n=24):
    names = ("BTC", "ETH", *(f"SY{i}" for i in range(2, n)))
    rng = np.random.default_rng(42)
    shape = (HISTORY + weeks * WEEK, n)
    beta = rng.uniform(0.6, 1.4, n)
    system = rng.normal(0.0003, 0.012, (shape[0], 1))
    other = rng.normal(0, 0.01, shape)
    close = 100 * np.exp(np.cumsum(system * beta + other, axis=0))
    p = [close * np.exp(rng.normal(0, 0.006, shape)) for _ in range(5)]
    high = np.max([close, *p], axis=0) * 1.002
    low = np.min([close, *p], axis=0) * 0.998
    q = rng.uniform(1e6, 5e6, shape)
    return Frame(
        midnight("2021-01-04"),
        names,
        np.stack([*p, high, low, close, q, q * rng.uniform(0.2, 0.8, shape)], axis=2),
    )


def hours():
    # first hour not eligible for execution, then five observed opens
    o = np.arange(100, 112, dtype=float)
    return np.stack((o, o + 3, o - 2, o + 1, o * 1000, o * 400), axis=1)


class DataTest(unittest.TestCase):
    def test_calendar_no_splicing_and_fields(self):
        x = hours()
        a = aggregate(x)
        self.assertEqual(a.shape, (2, 10))
        self.assertEqual(a[0].tolist(), [101, 102, 103, 104, 105, 108, 98, 106, 615000, 246000])
        x[3, 1:] = np.nan
        z = aggregate(x)
        np.testing.assert_array_equal(z[0, :5], a[0, :5])
        self.assertTrue(np.all(np.isnan(z[0, 5:])))
        np.testing.assert_array_equal(z[1], a[1])
        x[4] = np.nan
        self.assertTrue(np.isnan(aggregate(x)[0, 3]))
        with self.assertRaises(ValueError):
            aggregate(x[1:])

    def test_stable_instrument_split_and_persistence(self):
        p = fixture()
        self.assertFalse(any(reserved(c) for c in p.names[:2]))
        self.assertTrue(0 < sum(map(reserved, p.names)) < len(p.names))
        self.assertTrue(p.weeks == 4)
        self.assertFalse(p.x.flags.writeable)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "a.npz"
            save(p, root)
            r = read(root)
            self.assertEqual(r.names, p.names)
            self.assertEqual(r.first, p.first)
            np.testing.assert_array_equal(r.x, p.x)
            np.savez(root, unknown=np.zeros(1))
            with self.assertRaises(ValueError):
                read(root)

    def test_corrupt_rows_or_dates(self):
        p = fixture()
        for bad in (
            {"first": p.first + 1},
            {"first": p.first + 86400},
            {"x": p.x[:-1]},
            {"names": p.names[:2] + ("bad/path",) + p.names[3:]},
            {"names": p.names[::-1]},
        ):
            with self.assertRaises(ValueError):
                replace(p, **bad)
        for k, value in ((0, -1), (2, np.inf), (6, 400), (5, 0), (7, np.nan), (9, 9e9), (8, -1)):
            x = p.x.copy()
            x[HISTORY, 5, k] = value
            with self.assertRaises(ValueError):
                replace(p, x=x)
