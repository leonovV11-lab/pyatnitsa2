"""Minute volume and split execution on a fixed spot schedule."""

import unittest
from dataclasses import replace
from decimal import Decimal as D

from research_spot_portfolio import Terms
from research_spot_slices import Curve, assumptions, clocked, orders, sell_remaining

LIMIT = Terms(D(".01"), D(".01"), D(".01"), D(100000), D(5))
STAMP = 1800000000


def series(length=60):
    return [[STAMP + i * 60, 100.0, 102.0, 99.0, 101.0, 10.0, 1000.0] for i in range(length)]


class SliceTest(unittest.TestCase):
    def test_strict_minute_schedule_and_values(self):
        for index, value in [(0, STAMP), (1, 105), (4, 95), (2, 0), (5, -1), (6, 400)]:
            data = series()
            data[1][index] = value
            with self.assertRaises(ValueError):
                clocked(data, STAMP)
        self.assertEqual(len(clocked(series(0), STAMP)), 0)
        data = series()
        data[-1][0] += 60
        with self.assertRaises(ValueError):
            clocked(data, STAMP)
        with self.assertRaises(ValueError):
            assumptions("realtime")

    def test_participation_is_per_minute_and_orders_fit_one_budget(self):
        c = assumptions("p01")
        fills = orders(clocked(series(), STAMP), D(100), LIMIT, c, buy=True)
        self.assertEqual(len(fills), 10)
        self.assertTrue(all(f.units <= D(".10") for f in fills))
        self.assertLessEqual(sum(f.value for f in fills), D(100))
        self.assertTrue(all(f.price == D("100.15") for f in fills))
        fills = orders(clocked(series(), STAMP), D(1000), LIMIT, c, buy=True)
        self.assertEqual(len(fills), 15)
        self.assertEqual(sum(f.units for f in fills), D("1.50"))

    def test_no_fill_if_zero_or_too_late(self):
        data = series()
        for row in data[:16]:
            row[5] = row[6] = 0.0
        for mode in ("first", "p05", "p01", "adverse"):
            self.assertEqual(orders(clocked(data, STAMP), D(200), LIMIT, assumptions(mode), buy=True), [])
        for bad in (D(0), D("NaN"), D(-1), D("1.1")):
            with self.assertRaises(ValueError):
                Curve(bad, False)

    def test_residual_cannot_be_sold_twice(self):
        c = assumptions("p05")
        fills = orders(clocked(series(2), STAMP), D("1.03"), LIMIT, c, buy=False)
        self.assertEqual(len(fills), 2)
        leftover = sell_remaining(fills, D("1.03"))
        self.assertEqual(leftover, D(".03"))
        with self.assertRaises(ValueError):
            sell_remaining(fills, D(".95"))
        self.assertTrue(all(f.price == D("99.85") for f in fills))
        self.assertLess(sum(f.value for f in fills), D(100))

    def test_first_active_print_and_worst_minute_impact(self):
        data = series()
        data[0][-2:] = [0.0, 0.0]
        quotes = clocked(data, STAMP)
        fills = orders(quotes, D(1000), LIMIT, assumptions("first"), buy=True)
        self.assertEqual(len(fills), 1)
        self.assertEqual(fills[0].stamp, STAMP + 60)
        fair = orders(quotes, D(100), LIMIT, assumptions("p05"), buy=True)
        worst = orders(quotes, D(100), LIMIT, assumptions("adverse"), buy=True)
        self.assertGreater(worst[0].price, fair[0].price)
        term = replace(LIMIT, maximum=D(".2"))
        self.assertLessEqual(
            max(f.units for f in orders(quotes, D(100), term, assumptions("p05"), buy=True)), term.maximum
        )


class TimelineTest(unittest.TestCase):
    def test_schedule_must_not_reuse_turnover_or_cash(self):
        from research_spot_slices import clockbook

        t = {"signal": STAMP - 900, "entry": STAMP, "exit": STAMP + 3600, "symbol": "A"}

        def row(tick):
            return {"stamp": tick, "symbol": "A", "rows": [[tick, 100, 101, 99, 100, 10, 1000]]}

        q = [row(STAMP), row(STAMP + 3600)]
        self.assertEqual(len(clockbook([t], q)), 2)
        for malformed in (q[:1], q + q[:1], q + [row(STAMP + 7200)]):
            with self.assertRaises(ValueError):
                clockbook([t], malformed)
        with self.assertRaises(ValueError):
            clockbook([t, t], q)
        with self.assertRaises(ValueError):
            clockbook([dict(t, exit=STAMP + 60)], q[:1] + [row(STAMP + 60)])

    def test_partial_position_at_day_boundary(self):
        from research_spot_slices import mark

        a = orders(clocked(series(2), STAMP), D(100), LIMIT, assumptions("p05"), buy=True)
        self.assertGreater(len(a), 0)
        q = sum((f.units for f in a), D(0))
        b = orders(clocked(series(2), STAMP), q, LIMIT, assumptions("p05"), buy=False)
        sale = [replace(f, stamp=f.stamp + 3600) for f in b]
        self.assertEqual(mark(a, sale, STAMP, STAMP + 7200, D(120), LIMIT), 0)
        self.assertGreater(mark(a, sale, STAMP + 1800, STAMP + 7200, D(120), LIMIT), 0)
        self.assertLess(mark(a, sale, STAMP + 7300, STAMP + 7200, D(120), LIMIT), 0)
        end = mark(a, sale[:1], STAMP + 7300, STAMP + 7200, D(120), LIMIT)
        self.assertAlmostEqual(float(end), float(sale[0].value - sum(x.value for x in a)))
