import unittest

import numpy as np
import pandas as pd

from pressure_policy import DAY, HORIZON, STEP, WEEK, Interest
from research_pressure_data import DATA_START, START, Market
from research_pressure_model import build_panel, features, forecast_prices, trade_table


def constant_market():
    minutes = np.array([[100.0, 101, 99, 100, 100, 10000]] * 1200)
    five = np.array([[100.0, 101, 99, 100, 500, 50000]] * 240)
    return Market(minutes, five, np.ones(240, dtype=bool))


class ModelTests(unittest.TestCase):
    def test_feature_window_ends_before_future(self):
        btc = constant_market()
        end = DATA_START + 12 * 3600
        base = features("SOL", btc, btc, end=end)
        alt = constant_market()
        alt.five[48:51, 3] = 100.9
        alt.five[48 + 71, 3] = 100.8
        revised = features("SOL", alt, btc, end=end)
        self.assertEqual(base.stamp.iloc[0], DATA_START + 4 * 3600)
        self.assertEqual(base.reference.iloc[0], 100.0)
        self.assertTrue(base.valid.iloc[0])
        self.assertNotEqual(revised.actual6h.iloc[0], base.actual6h.iloc[0])
        pd.testing.assert_series_equal(
            base.drop(columns="actual6h").iloc[0],
            revised.drop(columns="actual6h").iloc[0],
        )
        alt.agreement[45] = False
        self.assertFalse(features("SOL", alt, btc, end=end).valid.iloc[0])

    def test_common_clock_with_parallel_assets(self):
        end = DATA_START + 10 * 3600
        frame = build_panel(
            {"BTC": constant_market(), "SOL": constant_market()}, workers=2, end=end
        )
        self.assertTrue((frame.groupby("stamp").size() == 2).all())
        self.assertEqual(len(frame), 24)
        self.assertEqual(frame.duplicated(["stamp", "asset"]).sum(), 0)

    def test_equal_day_weight_and_no_test_or_unmatured_labels(self):
        end = START + WEEK
        train = [START - 12 * DAY + i * STEP for i in range(9)] + [START - 4 * DAY]
        dates = train + [START - DAY - HORIZON, START - DAY, START, START + STEP]
        returns = [0.01] * 9 + [-0.02] + [0.4] * 4
        df = pd.DataFrame(
            {
                "stamp": dates,
                "valid": True,
                "asset": "BTC",
                "price_key": 0,
                "actual6h": returns,
            }
        )
        result = forecast_prices(df, START, end)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result.iloc[0].p_up, 0.5)
        self.assertAlmostEqual(result.iloc[0].q10, -0.02)
        self.assertAlmostEqual(result.iloc[0].q90, 0.01)
        self.assertEqual(result.iloc[0].train_count, 10)
        df.loc[df.stamp >= START - DAY - HORIZON, "actual6h"] = -0.45
        altered = forecast_prices(df, START, end)
        pd.testing.assert_frame_equal(result, altered)

    def test_gate_uses_mature_fills_and_full_days_only(self):
        seq = [
            Interest(START - i * DAY, 0.008, False, False, False) for i in range(3, 43)
        ]
        table = trade_table({0: seq}, START, START + WEEK)
        self.assertEqual(table[(START, 0)].days, 40)
        self.assertEqual(table[(START, 2)].n, 0)
        self.assertEqual(
            table,
            trade_table(
                {0: seq + [Interest(START - DAY, -1, False, False, True)]},
                START,
                START + WEEK,
            ),
        )
