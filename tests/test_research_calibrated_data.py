import unittest

import numpy as np

from research_calibrated_data import Extended, compare_prefix, universe
from research_forecast_data import FIRST, WARM, WEEK


class ExtendedDataTest(unittest.TestCase):
    def test_venue_calendar_no_renaming_and_prefix_is_immutable(self):
        x = np.full((WARM + 14, 3, 9), np.nan)
        p = Extended("bitget", FIRST, ("ABC", "BTC", "ETH"), x)
        a = p.section(FIRST + WEEK, 1)
        self.assertEqual((a.venue, a.first, a.days), ("bitget", FIRST + WEEK, 7))
        self.assertFalse(a.x.flags.writeable)
        with self.assertRaises(ValueError):
            p.section(FIRST + WEEK, 2)
        with self.assertRaises(ValueError):
            Extended("unknown", FIRST, p.names, x)
        y = x[: WARM + 7, 1:].copy()
        q = Extended("bitget", FIRST, ("BTC", "ETH"), y)
        compare_prefix(q, p)
        z = x.copy()
        z[WARM, 1, 1] = 20.0
        with self.assertRaises(ValueError):
            compare_prefix(q, Extended("bitget", FIRST, p.names, z))

    def test_invalid_prices_and_calendar(self):
        x = np.full((WARM + 7, 2, 9), np.nan)
        for price in (float("inf"), 0.0, -10.0):
            x[-1, -1, 1] = price
            with self.assertRaises(ValueError):
                Extended("bitget", FIRST, ("BTC", "ETH"), x)
        x[-1, -1, 1] = 3.0
        x[-1, -1, 3:8] = [2, 1, 1, 70, 1]
        with self.assertRaises(ValueError):
            Extended("bitget", FIRST, ("BTC", "ETH"), x)
        with self.assertRaises(ValueError):
            Extended("bitget", FIRST + 1, ("BTC", "ETH"), x)

    def test_partition_has_no_overlap_or_unknown_source(self):
        self.assertEqual(universe("binance", "ALT", {"ALT"}, {"MOON"}), "original")
        self.assertEqual(universe("kucoin", "ALT", {"ALT"}, {"MOON"}), "added")
        self.assertEqual(universe("okx", "MOON", {"ALT"}, {"MOON"}), "transfer")
        self.assertEqual(universe("bitget", "ETH", {"ALT"}, {"MOON"}), "anchor")
        self.assertEqual(universe("bybit", "ETH", {"ALT"}, {"MOON"}), "original")
        with self.assertRaises(ValueError):
            universe("okx", "ALT", {"ALT"}, {"ALT"})
        with self.assertRaises(ValueError):
            universe("other", "ETH", set(), set())
