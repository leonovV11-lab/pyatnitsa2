import unittest
from decimal import Decimal as D

import numpy as np

from research_launch_okx_daycheck import aggregate, meets, summarize, trade
from research_launch_okx_fills import Grid
from research_launch_okx_source import START


def bar(v=5000.0, price=1.0):
    return np.asarray([price, price, price, price, v, v * price, int(v > 0)])


def sample():
    return np.stack([bar()] * 10), np.stack([bar(price=1.1)] * 30)


G = Grid(D("0.0001"), D("0.00001"), 1000)


class MinuteReplayTests(unittest.TestCase):
    def test_consistency_and_ignore_zero_trade_prices(self):
        x = np.stack(
            [bar(0.0, 2.0), bar(7.0), bar(1.0, 1.12), bar(2.0, 0.9), bar(0.0, 0.5)]
        )
        c = aggregate(x)
        self.assertEqual(c[:5].tolist(), [1.0, 1.12, 0.9, 0.9, 10.0])
        self.assertAlmostEqual(c[5], 9.92)
        self.assertTrue(meets(c, x))
        self.assertFalse(meets(bar(10.0), x))
        z = np.stack([bar(0.0, 1.07)] * 5)
        self.assertTrue(meets(bar(0.0, 1.07), z))
        self.assertFalse(meets(bar(0.0, 1.1), z))
        self.assertRaises(ValueError, aggregate, x[:3])
        x[1] = np.nan
        self.assertRaises(ValueError, aggregate, x)

    def test_multiple_purchases_without_overspending_and_one_guard(self):
        start, end = sample()
        v, events = trade(G, 1.0, 100.0, start, end)
        self.assertEqual(v["bought"], 1)
        self.assertEqual(v["buys"], 2)
        self.assertEqual(v["sales"], 2)
        self.assertLessEqual(v["spent"], 100.0)
        self.assertGreater(v["pnl"], 8.0)
        self.assertAlmostEqual(v["pnl"], sum(e["cash"] for e in events))
        self.assertEqual([e["minute"] for e in events], [5, 6, 330, 331])
        start[4] = bar(price=0.99)
        self.assertEqual(trade(G, 1.0, 100.0, start, end)[0]["bought"], 0)

    def test_per_minute_minimum_cap_and_writeoff(self):
        start, end = sample()
        start[5:] = bar(v=770.0)
        self.assertEqual(trade(G, 1.0, 100.0, start, end)[1], [])
        start[9] = bar(v=2500.0)
        end[:] = bar(v=0.0)
        v, events = trade(G, 1.0, 100.0, start, end)
        self.assertEqual(v["buys"], 1)
        self.assertEqual(v["sales"], 0)
        self.assertAlmostEqual(v["pnl"], -25 * 1.0015)
        self.assertTrue(v["writeoff"] > 0)
        self.assertEqual(events[0]["minute"], 9)
        self.assertRaises(ValueError, trade, G, 1.0, 100.0, start, end[:-1])

    def test_all_days_including_no_position_and_separate_budgets(self):
        a, b = sample()
        inputs = {
            (START, "Y"): (np.stack([bar(5e4 / 12)] * 12), a, b, G),
            (START, "Z"): (np.stack([bar(5e4 / 12)] * 12), a, b, G),
        }
        jobs = [
            {
                "symbol": s + "-USDT",
                "order": i,
                "policy": "analog",
                "tick": START,
                "reference": 1.0,
                "hour": 5e4,
            }
            for i, s in enumerate(["Y", "Z"])
        ]
        summary, rows, days, fills = summarize("analog", jobs, inputs)
        self.assertEqual(summary["bought"], 2)
        self.assertEqual(len(days), 14)
        self.assertEqual(summary["empty"], 13)
        self.assertLessEqual(sum(e["spent"] for e in rows), 100.0)
        self.assertAlmostEqual(sum(e["cash"] for e in fills), summary["final"] - 1000.0)
        self.assertEqual(sum(e["hit"] for e in days), summary["hit"])
        jobs[0]["reference"] = 1.012
        self.assertRaises(ValueError, summarize, "analog", jobs, inputs)
