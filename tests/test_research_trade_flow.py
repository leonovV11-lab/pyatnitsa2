import unittest

from research_trade_flow import trade_flow_decision


class TradeFlowTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"stamp": start, "matched": True, "first_ms": start * 1000, "last_ms": start * 1000 + 59999,
             "count": 20, "buy_quote": 100.0, "sell_quote": 50.0}
            for start in (600, 660)
        ]

    def test_each_minute_must_show_positive_buy_pressure(self):
        self.assertEqual(trade_flow_decision(self.rows, signal_time=720), "buy_pressure")
        for sell in (100, 101):
            self.rows[0]["sell_quote"] = sell
            self.assertEqual(trade_flow_decision(self.rows, signal_time=720), "no_buy_pressure")

    def test_rejects_gaps_duplicate_minutes_unclosed_or_stale_data(self):
        for rows in (self.rows[:-1], self.rows[::-1], self.rows[:1] * 2):
            self.assertEqual(trade_flow_decision(rows, signal_time=720), "unverified")
        for stamp in (660, 719, 780):
            self.assertEqual(trade_flow_decision(self.rows, signal_time=stamp), "unverified")

    def test_missing_or_invalid_data_is_distinct_from_a_negative_signal(self):
        self.rows[0]["sell_quote"] = 120.0
        for invalid in ({"matched": False}, {"count": 0}, {"last_ms": 720000}, {"first_ms": 659999},
                        {"sell_quote": -1}, {"buy_quote": float("nan")}, {"buy_quote": True},
                        {"sell_quote": float("inf")}, {"sell_quote": 0, "buy_quote": 0}):
            with self.subTest(invalid=invalid):
                rows = [self.rows[0], {**self.rows[1], **invalid}]
                self.assertEqual(trade_flow_decision(rows, signal_time=720), "unverified")
