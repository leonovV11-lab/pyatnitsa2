"""Outcome assignment is separate from all causal decisions."""

import unittest

import numpy as np

from research_launch_carry_quality import Tape, compare, spearman
from research_launch_carry_rank import WINDOW, decide, screened
from research_launch_day_source import origin

T = origin("2026-12-01")
NAMES = ("AAAUSDT", "BNBUSDT", "BTCUSDT", "UUSDT")


def setup(h):
    x = np.tile(np.linspace(90.0, 100.0, WINDOW)[:, None], (1, 4))
    x[-193, 0] = 130.0
    x[-1, :] = 100.0 + h
    v = decide(T + 12 * h, NAMES, x, np.full((24, 4), 40000.0), np.ones(4, bool))
    return v, screened(v)


class Outcomes(unittest.TestCase):
    def test_final_boundary_included_no_wrap(self):
        log = Tape(T, NAMES)
        for i in range(25):
            log.add(*setup(i))
        rows, hours = log.seal(np.array([101.0, 110.0, 121.0, np.nan]))
        self.assertEqual(len(rows["tick"]), 100)
        np.testing.assert_allclose(rows["ret24"][:4], 0.24)
        np.testing.assert_allclose(
            rows["ret24"][4:7], np.array([101, 110, 121]) / 101.0 - 1
        )
        self.assertTrue(np.isnan(rows["ret24"][7:]).all())
        self.assertEqual(rows["rank"][:4].tolist(), [0, 1, 2, 3])
        self.assertEqual(rows["clean_rank"][:4].tolist(), [0, 1, 2, 0])
        self.assertEqual(hours[0]["eligible"], 4)
        self.assertEqual(hours[1]["known"], 3)
        z = compare(hours)
        self.assertEqual(z["leaders"]["paired"], 2)
        self.assertEqual(z["leaders"]["missing"], 70)
        self.assertEqual(z["midnight"]["paired"], 1)
        self.assertAlmostEqual(z["midnight"]["delta"], 0.0)
        self.assertEqual(z["leaders"]["right_edge"], 69)
        self.assertEqual(z["leaders"]["market_gap"], 1)

    def test_gaps_at_outcome_do_not_change_rank(self):
        a, b = Tape(T, NAMES), Tape(T, NAMES)
        for i in range(24):
            x, y = setup(i)
            a.add(x, y)
            b.add(x, y)
        u, h = a.seal(np.full(4, np.nan))
        w, _ = b.seal(np.ones(4))
        for k in ("tick", "asset", "rank", "price", "score"):
            np.testing.assert_array_equal(u[k], w[k])
        self.assertTrue(np.isnan(u["ret24"]).all())
        self.assertIsNone(compare(h)["leaders"]["delta"])

    def test_order_and_tied_rank_correlation(self):
        log = Tape(T, NAMES)
        self.assertRaises(ValueError, log.add, *setup(1))
        x = np.array([9.0, 9.0, 2.0, 6.0])
        rho = spearman(x, -x)
        self.assertIsNotNone(rho)
        if rho is not None:
            self.assertAlmostEqual(rho, -1.0)
        self.assertIsNone(spearman(x, x * 0))
