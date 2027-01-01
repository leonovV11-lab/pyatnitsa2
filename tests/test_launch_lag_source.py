"""Moscow windows, archive seams and alignment of delisted symbols."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_launch_day_source import origin
from research_launch_lag_source import DATES, inputs, locate, periods, windows
from research_launch_universe_data import calendar


class TestSeries(unittest.TestCase):
    def test_disjoint_and_complete(self):
        self.assertEqual(periods("earlier"), ("extra",))
        self.assertEqual(periods("later"), ("extra", "past", "year", "next"))
        self.assertEqual(DATES["earlier"][1], DATES["later"][0])
        for k, size in (("earlier", 51), ("later", 790)):
            lo, hi = DATES[k]
            self.assertEqual((hi - lo) // 288, size)
            tags = locate(lo, hi, periods(k))
            self.assertEqual(len(tags), size + 2)
            self.assertEqual(tags[-1], (periods(k)[-1], calendar(periods(k)[-1])[-1]))
        self.assertEqual(DATES["later"][1], origin("2026-12-30"))
        with self.assertRaises(ValueError):
            periods("just_the_good_days")

    def test_overlap_and_missing_dates(self):
        a, b = DATES["later"]
        for parts in (
            ("past", "year", "next"),
            ("extra", "extra", "past", "year", "next"),
        ):
            with self.assertRaises(ValueError):
                locate(a, b, parts)
        with self.assertRaises(ValueError):
            locate(a + 1, b + 1, periods("later"))

    def test_midnight_reindex_no_fill(self):
        calls = []

        def load(part, tag):
            m = len(calls)
            calls.append((part, tag))
            keys = ("A-USDT", "B-USDT") if not m else ("B-USDT", "C-USDT")
            z = np.empty((288, 2, 6))
            z[:, 0, :] = np.arange(288)[:, None] + 288 * m
            z[:, 1, :] = z[:, 0, :] + 10000
            return keys, z

        a = origin("2024-10-31")
        seq = list(windows(a, a + 576, ("A-USDT", "B-USDT"), ("extra", "past"), load))
        self.assertEqual(len(seq), 2)
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[2], ("past", "2024-11-01"))
        (t, x), (u, y) = seq
        self.assertEqual((t, u), (a, a + 288))
        self.assertEqual(x.shape, (576, 2, 6))
        self.assertEqual(x[0, 0, 0], 60)
        self.assertEqual(x[227, 1, 0], 10287)
        self.assertTrue(np.isnan(x[228:, 0]).all())
        self.assertEqual(x[288, 1, 0], 348)
        self.assertEqual(x[-1, 1, 0], 635)
        np.testing.assert_equal(x[288:], y[:288])

    def test_wrong_source(self):
        with self.assertRaises(ValueError):
            inputs("later", {"extra": (Path("x"), "x")})
        with patch(
            "research_launch_lag_source.read_seal",
            return_value={"active": ["BTC-USDT"]},
        ), self.assertRaises(ValueError):
            inputs("earlier", {"extra": (Path("x"), "x")})
