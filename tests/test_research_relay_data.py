"""Only closed hours may affect a decision. A blank source is never backfilled."""

import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_relay_data import (
    FIELDS,
    HISTORY,
    KC,
    KV,
    OPEN,
    UC,
    UV,
    WEEK,
    C,
    Panel,
    Q,
    read,
    save,
)
from research_relay_features import (
    FAMILIES,
    GATES,
    confirm_count,
    features,
    first_count,
    scores,
    span_sum,
)
from research_spot_portfolio import Terms, midnight


def fixture(weeks=2):
    shape = (HISTORY + weeks * WEEK, 5)
    rng = np.random.default_rng(38)
    p = 50 * np.exp(rng.normal(0, 0.009, shape).cumsum(axis=0))
    op = np.r_[p[:1], p[:-1]]
    q = rng.uniform(1.2e6, 8e6, shape)
    u = q / p
    x = np.stack(
        (
            op,
            np.maximum(op, p) * 1.01,
            np.minimum(op, p) * 0.99,
            p,
            u,
            q,
            q * rng.uniform(0.25, 0.75, shape),
            p * rng.uniform(990, 1010, shape),
            u * rng.uniform(0.3, 1, shape),
            p * rng.uniform(0.99, 1.01, shape),
            u * rng.uniform(0.3, 1, shape),
        ),
        axis=2,
    )
    rule = Terms(*map(D, (".01", ".01", ".01", "1000", "5")))
    return Panel(midnight("2024-01-01"), ("BTC", "ETH", "BNB", "ADA", "SOL"), x, (rule,) * 5)


class DataTest(unittest.TestCase):
    def test_roundtrip(self):
        p = fixture()
        self.assertEqual(p.weeks, 2)
        self.assertEqual(p.x.shape[2], len(FIELDS))
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "fixture.npz"
            save(p, path)
            z = read(path)
            self.assertEqual((p.first, p.symbols, p.terms), (z.first, z.symbols, z.terms))
            np.testing.assert_array_equal(z.x, p.x)
            with self.assertRaises(ValueError):
                np.savez(path, o=np.zeros(2))
                read(path)

    def test_invalid_prices_or_shape(self):
        p = fixture()
        for opts in (
            {"first": p.first + 86400},
            {"first": p.first + 1},
            {"symbols": p.symbols[::-1]},
            {"terms": p.terms[1:]},
            {"x": p.x[:-1]},
            {"x": p.x[:HISTORY]},
        ):
            with self.assertRaises(ValueError):
                replace(p, **opts)
        for column, value in ((Q, 0), (OPEN, -1), (KV, np.inf), (C, np.nan), (UC, 0)):
            x = p.x.copy()
            x[HISTORY, 1, column] = value
            with self.assertRaises(ValueError):
                replace(p, x=x)
        x = p.x.copy()
        x[HISTORY, 1] = np.nan
        replace(p, x=x)

    def test_open_price_survives_interrupted_hour(self):
        p = fixture()
        x = p.x.copy()
        x[HISTORY, 1, 1:7] = np.nan
        z = replace(p, x=x)
        self.assertTrue(np.isfinite(z.x[HISTORY, 1, OPEN]))
        self.assertFalse(np.isfinite(z.x[HISTORY, 1, C]))

    def test_foreign_volume_on_identical_hours(self):
        from research_relay_features import _foreign

        x = np.ones((240, 5))
        v = x.copy()
        v[45:78] = np.nan
        demand, gap = _foreign(x, x, x, v, np.array([239]), 6)
        np.testing.assert_allclose(demand[:, 1:], 0, atol=1e-10)
        np.testing.assert_allclose(gap[:, 1:], 0, atol=1e-10)

    def test_closed_only(self):
        x = np.arange(12.0).reshape(6, 2)
        x[1, 0] = np.nan
        y = span_sum(x, np.array([3, 5]), 3)
        np.testing.assert_allclose(y, [[np.nan, 9], [18, 21]])

    def test_no_future_prices(self):
        p = fixture()
        x = p.x.copy()
        row = 19
        t = HISTORY + row * 6
        x[t:] = x[t:, ::-1]
        a = features(p)
        b = features(replace(p, x=x))
        self.assertEqual(a.main.shape, (first_count(), 56, 5))
        self.assertEqual(a.aux.shape, (confirm_count(), 56, 5))
        self.assertEqual(len(FAMILIES), 12)
        self.assertEqual(len(GATES), 10)
        for u, v in ((a.main, b.main), (a.aux, b.aux), (a.gates, b.gates)):
            np.testing.assert_array_equal(u[:, : row + 1], v[:, : row + 1])
        self.assertFalse(np.array_equal(a.main[:, row + 1 :], b.main[:, row + 1 :], equal_nan=True))
        self.assertFalse(np.isfinite(a.main[:16, :, 0]).any())  # BTC is the numeraire
        self.assertTrue(np.isfinite(a.main[:16, :, 1:]).all())
        self.assertGreater(np.isfinite(a.main[16:24]).mean(), 0.85)
        self.assertTrue(np.isfinite(a.main[24:]).all())
        self.assertGreater(np.isfinite(a.aux).mean(), 0.95)
        one = scores(a, np.array([0, 2, 4, 9]))
        many = np.vstack([scores(a, np.array([s])) for s in (0, 2, 4, 9)])
        np.testing.assert_array_equal(one, many)

    def test_foreign_publication_buffer(self):
        p = fixture()
        x = p.x.copy()
        x[HISTORY - 1, :, 7:] = np.nan
        a = features(p)
        b = features(replace(p, x=x))
        np.testing.assert_array_equal(a.main[:, 0], b.main[:, 0])
        self.assertFalse(np.array_equal(a.main[:16, 1], b.main[:16, 1], equal_nan=True))

    def test_missing_source_and_turnover(self):
        p = fixture()
        x = p.x.copy()
        x[:, :, [KC, KV, UC, UV]] = np.nan
        x[HISTORY - 1, :, 4:7] *= 0.0001
        z = features(replace(p, x=x))
        self.assertFalse(np.isfinite(z.main[:8]).any())
        self.assertFalse(scores(z, np.arange(0, 2048, 41))[:, 0].any())
        self.assertFalse(scores(z, np.array([0])).any())
