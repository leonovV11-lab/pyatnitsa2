import unittest

import numpy as np

from research_pressure_data import (
    DATA_END,
    END,
    FIVE,
    MINUTE,
    START,
    compare,
    events,
    page_array,
)


def sample():
    return {
        "retCode": 0,
        "result": {
            "category": "spot",
            "symbol": "ETHUSDT",
            "list": [
                [str(t * 1000), "12", "13", "11", "12", "1", "12"]
                for t in range(240, -1, -60)
            ],
        },
    }


class DataTests(unittest.TestCase):
    def test_strict_identity_grid_and_ohlc(self):
        x = sample()
        bars = page_array(x, "ETH", 0, 300, MINUTE)
        self.assertEqual(bars.shape, (5, 6))
        self.assertRaises(ValueError, page_array, x, "BTC", 0, 300, MINUTE)
        self.assertRaises(ValueError, page_array, x, "ETH", 0, 300, FIVE)
        for column, value in [
            (0, "0"),
            (0, "240001"),
            (1, "0"),
            (2, "11"),
            (4, "nan"),
            (5, "-1"),
        ]:
            x = sample()
            x["result"]["list"][0][column] = value
            self.assertRaises(ValueError, page_array, x, "ETH", 0, 300, MINUTE)

    def test_bar_disagreement_and_inactivity_are_distinct(self):
        a = page_array(sample(), "ETH", 0, 300, MINUTE)
        b = np.array([[12, 13, 11, 12, 5, 60]], dtype=float)
        self.assertTrue(compare(a, b)[0])
        b[0, 1] += 0.1
        self.assertFalse(compare(a, b)[0])
        b[0, 1] -= 0.1
        a[1, 4:] = 0
        b[0, 4:] = [4, 48]
        self.assertTrue(compare(a, b)[0])

    def test_calendar(self):
        self.assertEqual(END - START, 52 * 604800)
        self.assertLess(END, DATA_END)
        self.assertEqual(len(events()), 13)
        self.assertEqual(len([s for s in events() if START <= s < END]), 8)
