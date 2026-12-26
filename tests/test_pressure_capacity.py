import itertools
import unittest

import numpy as np
import pandas as pd

from pressure_policy import DAY, HORIZON, MSK, WEEK
from research_pressure_book import Mode, replay
from research_pressure_capacity import CapacityPath, capacity, ceiling, common_move
from research_pressure_data import DATA_START, Market
from research_pressure_execution import Sale

T = DATA_START + DAY - MSK
E = T + 2 * WEEK


def market():
    bars = np.array([[100.0, 100.0, 100.0, 100.0, 10, 1000]] * ((E - DATA_START) // 60))
    return Market(bars, np.empty((0, 6)), np.empty(0))


def idea(stamp, asset):
    return {
        "stamp": stamp,
        "asset": asset,
        "reference": 100.0,
        "distance": 0.02,
        "turnover": 1e6,
        "pressure": 3.0,
        "group": 0,
        "eligible": True,
        "admitted": False,
        "event_risk": False,
        "adjusted": 0.01,
    }


class CapacityTests(unittest.TestCase):
    def test_max_two_winners_from_one_wave_not_an_unlimited_sum(self):
        x = market()
        items = [
            CapacityPath(
                T + 60, 100.0, 0.2, (Sale(20, 19, 1.0, "time", 110.0, 110.0),), x
            )
            for _ in range(4)
        ]
        self.assertAlmostEqual(ceiling(items, T, T + WEEK), 0.2 * 2 * 0.0978)
        self.assertEqual(ceiling([], T, T + WEEK), 0.0)

    def test_simultaneous_mark_can_increase_second_order_equity(self):
        x = market()
        x.minute[(T - DATA_START) // 60, 3] = 120.0
        items = [
            CapacityPath(
                T + 60, 100.0, 0.2, (Sale(20, 19, 1.0, "time", 110.0, 110.0),), x
            )
            for _ in range(2)
        ]
        self.assertGreater(ceiling(items, T, T + WEEK), 0.2 * 2 * 0.0978)

    def test_previous_partial_proceeds_are_not_current_week_profit(self):
        x = market()
        cut = T + WEEK
        x.minute[(cut - DATA_START) // 60 - 1, 3] = 110.0
        item = CapacityPath(
            cut - 29 * 60,
            100.0,
            0.2,
            (
                Sale(20, 19, 0.5, "tp1", 160.0, 160.0),
                Sale(30, 29, 0.5, "time", 100.0, 100.0),
            ),
            x,
        )
        self.assertGreater(ceiling([item], T, cut), 0.06)
        self.assertEqual(ceiling([item], cut, E), 0.0)
        self.assertTrue(item.carried(cut))

    def test_winners_with_odd_units_do_not_exceed_limit(self):
        x = market()
        item = CapacityPath(
            T + 60,
            100.0,
            0.2,
            (
                Sale(2, 1, 0.5, "tp1", 105.0, 105.0),
                Sale(3, 2, 0.5, "tp2", 120.0, 120.0),
            ),
            x,
        )
        n = 10_000_001
        take = (n // 2 * 105 + (n - n // 2) * 120) * 0.998 / n
        self.assertGreaterEqual(ceiling([item], T, T + WEEK), 0.2 * (take / 100.0 - 1))

    def test_invalid_future_and_duplicate_rows_rejected(self):
        x = market()
        with self.assertRaises(ValueError):
            capacity(pd.DataFrame([idea(T, "BTC")] * 2), {"BTC": x}, T, E)
        with self.assertRaises(ValueError):
            capacity(pd.DataFrame([idea(E, "BTC")]), {"BTC": x}, T, E)

    def test_all_subsets_and_both_orderings_fit_weekly_bound(self):
        # Includes same-clock choices, a partially sold trade across Monday and a final ineligible entry.
        markets = {asset: market() for asset in ("BTC", "ETH", "DOT")}
        cut = T + WEEK
        idx = (cut - DATA_START) // 60
        markets["BTC"].minute[idx - 10 : idx + 5, :4] = 103.1
        markets["BTC"].minute[idx + 5 : idx + 30, :4] = 106.2
        markets["ETH"].minute[idx + 40 : idx + 50, :4] = 97.0
        markets["DOT"].minute[idx + 42 : idx + 60, :4] = 106.1
        rows = pd.DataFrame(
            [
                idea(cut - 1800, "BTC"),
                idea(cut, "ETH"),
                idea(cut, "BTC"),
                idea(cut, "DOT"),
                idea(cut + 1800, "DOT"),
                idea(E - HORIZON, "BTC"),
            ]
        )
        limits = capacity(rows, markets, T, E)
        self.assertEqual(limits[0]["entries"], 1)
        self.assertEqual(limits[1]["carried"], 1)
        self.assertEqual(limits[1]["entries"], 3)
        self.assertGreater(limits[1]["upper_pct"], 0.0)
        self.assertLess(limits[1]["upper_pct"], limits[1]["whole_carry_pct"])
        for subset in itertools.product([False, True], repeat=len(rows) - 1):
            for reverse in (False, True):
                book = replay(
                    rows.loc[[*subset, True]],
                    markets,
                    Mode("test", require_edge=False, reverse=reverse),
                    start=T,
                    end=E,
                )
                for actual, limit in zip(book.weeks, limits, strict=True):
                    self.assertLessEqual(
                        actual["return_pct"], limit["upper_pct"] + 1e-9
                    )

    def test_common_move_uses_concurrent_exposure_not_sum_of_percentages(self):
        rows = common_move(
            np.array([0, 0.1, 0.40, 0.45]), np.array([0, 1, 2, 2]), minutes=3
        )
        self.assertEqual(rows["multi_minutes"], 2)
        self.assertEqual(rows["over_1_5_minutes"], 2)
        self.assertAlmostEqual(rows["peak_shock_pct"], 2.25)
        with self.assertRaises(ValueError):
            common_move(np.array([0, 1.1]), np.array([0, 1]), minutes=1)
