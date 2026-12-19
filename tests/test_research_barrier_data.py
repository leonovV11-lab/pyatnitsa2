"""Only earlier OKX candles may influence a ranking."""

import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_barrier_data import DAY, HISTORY, WEEK, Series, load_file, save
from research_barrier_signals import ENTRIES, choices, decode_entry
from research_spot_portfolio import Terms, midnight


def fixture(weeks=3, flat=False):
    shape = (HISTORY + weeks * WEEK, 5)
    rng = np.random.default_rng(411)
    close = 100.0 * np.exp(rng.normal(0, 0.002, shape).cumsum(axis=0)) if not flat else np.full(shape, 100.0)
    op = np.r_[close[:1], close[:-1]]
    q = rng.uniform(180000, 1300000, shape) if not flat else np.full(shape, 200000.0)
    x = np.stack(
        (op, np.maximum(op, close) * 1.003, np.minimum(op, close) * 0.997, close, q / close, q), axis=2
    )
    terms = Terms(*map(D, (".01", ".001", ".001", "100000", "5")))
    return Series(
        midnight("2021-01-04"), ("BTC", "ETH", "LTC", "ADA", "SOL"), x, (terms,) * 5, (D(1000000),) * 5
    )


class InputTest(unittest.TestCase):
    def test_calendar_and_file(self):
        p = fixture()
        self.assertEqual(DAY, 96)
        self.assertEqual(p.weeks, 3)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.npz"
            save(p, f)
            other = load_file(f)
            self.assertEqual(other.terms, p.terms)
            self.assertEqual(other.max_quote, p.max_quote)
            np.testing.assert_array_equal(other.x, p.x)
            np.savez(f, key=np.zeros(4))
            with self.assertRaises(ValueError):
                load_file(f)

    def test_invalid_clock_or_price(self):
        p = fixture()
        for bad in (
            {"x": p.x[:-1]},
            {"first": p.first + 86400},
            {"first": p.first + 900},
            {"symbols": p.symbols[::-1]},
            {"max_quote": p.max_quote[:-1]},
            {"terms": (None,) * 5},
        ):
            with self.assertRaises(ValueError):
                replace(p, **bad)
        for k, q in ((0, -3), (1, 0), (2, 10000), (3, np.nan), (5, 0)):
            x = p.x.copy()
            x[HISTORY, 0, k] = q
            with self.assertRaises(ValueError):
                replace(p, x=x)
        x = p.x.copy()
        x[:, 3, :] = np.nan
        p2 = replace(p, x=x)
        self.assertFalse((choices(p2).buys == 4).any())

    def test_no_future_information(self):
        p = fixture()
        a = choices(p)
        self.assertEqual(a.buys.shape, (ENTRIES, p.weeks, 28))
        self.assertGreater(np.count_nonzero(a.buys), 1000)
        x = p.x.copy()
        x[HISTORY + 24 :] = x[HISTORY + 24 :, ::-1]
        z = choices(replace(p, x=x))
        np.testing.assert_array_equal(a.buys[:, 0, :2], z.buys[:, 0, :2])
        self.assertTrue(np.any(a.buys[:, 0, 2:] != z.buys[:, 0, 2:]))
        self.assertEqual(len({tuple(decode_entry(i).values()) for i in range(ENTRIES)}), ENTRIES)

    def test_four_hour_floor_inclusive(self):
        import math

        p = fixture()
        x = p.x.copy()
        q = np.random.default_rng(413).integers(6200000, 6250000, 16) / 100
        q[-1] = round(1e6 - math.fsum(q[:-1]), 2)
        x[HISTORY - 16 : HISTORY, 0, 5] = q
        x[HISTORY - 16 : HISTORY, 0, 4] = q / x[HISTORY - 16 : HISTORY, 0, 3]
        self.assertTrue((choices(replace(p, x=x)).buys[:, 0, 0] == 1).any())
        x = x.copy()
        x[HISTORY - 1, 0, 5] -= 0.01
        self.assertFalse((choices(replace(p, x=x)).buys[:, 0, 0] == 1).any())

    def test_filter_preceding_volume(self):
        p = fixture()
        x = p.x.copy()
        x[HISTORY - 16 : HISTORY, :, 4:] *= 0.0001
        self.assertFalse(choices(replace(p, x=x)).buys[:, 0, 0].any())
