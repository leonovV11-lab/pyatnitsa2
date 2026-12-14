import unittest

import numpy as np

from paper_holdout import DAY, FIRST, SYMBOLS, block_bootstrap, simulate


class PaperHoldoutTests(unittest.TestCase):
    def test_constant_prices_charge_both_sides_and_cash_stays_flat(self):
        prices = {symbol: [100.0] * 96 for symbol in SYMBOLS}
        signals = {1: SYMBOLS, 2: SYMBOLS, 94: SYMBOLS}
        result, _ = simulate(prices, signals, FIRST, FIRST + DAY, 0.00175)
        self.assertEqual(result["trades"], 1)
        self.assertAlmostEqual(result["net_pct"], 25 * (0.99825 / 1.00175 - 1))
        flat, _ = simulate(prices, {}, FIRST, FIRST + DAY, 0.0035)
        self.assertEqual(flat["net_pct"], 0)

    def test_pre_window_signal_isnt_traded_and_last_bar_rejected(self):
        prices = {symbol: [100.0] * 96 for symbol in SYMBOLS}
        result, _ = simulate(prices, {0: SYMBOLS, 88: SYMBOLS}, FIRST, FIRST + DAY, 0)
        self.assertEqual(result["trades"], 0)

    def test_bootstrap_of_known_constant_is_reproducible(self):
        returns = np.ones(10) * -0.02
        first = block_bootstrap(returns, 100)
        self.assertEqual(first, block_bootstrap(returns, 100))
        self.assertEqual(first["share_of_paths_positive_mean"], 0)
        for endpoint in first["mean_day_pct_resample_interval"]:
            self.assertAlmostEqual(endpoint, -2)
