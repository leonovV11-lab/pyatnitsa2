import math
import unittest

from research_relay_minutes import minute_map, paired


class MinuteTest(unittest.TestCase):
    def setUp(self):
        self.items = [
            {
                "symbol": "BTC",
                "stamp": 3600,
                "status": "ok",
                "rows": [[3600, 100, 103, 99, 102, 2, 200], [3660, 101, 103, 99, 100, 0, 0]],
            },
            {"symbol": "BTC", "stamp": 7200, "status": "ok", "rows": [[7200, 105, 107, 104, 104, 20, 2100]]},
        ]

    def test_foreign_time_or_duplicate_fails(self):
        for rows in (
            [self.items[0]["rows"][0]] * 2,
            [[5400, 100, 103, 99, 102, 2, 200]],
            [[3600, 100, 103, 99, 102, 2, math.inf]],
            [[3600, 100, 108, 102, 105, 2, 200]],
        ):
            with self.assertRaises(ValueError):
                minute_map([{**self.items[0], "rows": rows}], 0)

    def test_skip_missing_and_zero_turnover(self):
        self.assertEqual(minute_map(self.items, 60), {})
        self.assertEqual(minute_map(self.items, 0)[3600, "BTC"], (100, 200))
        trade = {
            "symbol": "BTC",
            "entry": 3600,
            "exit": 7200,
            "debit": 50,
            "credit": 52,
            "open": 100,
            "close": 105,
        }
        out = paired(minute_map(self.items, 0), [trade])
        self.assertEqual(out["matched"], 1)
        self.assertEqual(out["large"], 1)
        self.assertEqual(out["different"], 0)
        self.assertIsNone(paired({}, [trade])["median_delta_bps"])
