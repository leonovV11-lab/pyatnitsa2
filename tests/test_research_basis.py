import unittest

from research_basis import INTERVAL, LOOKBACK, Bar, signals

BOUNDARY = 1800000000
LAST = BOUNDARY - INTERVAL


def candle(price, turnover=100_000):
    return Bar(price + 0.1, price - 0.1, price, turnover)


class BasisStudyTests(unittest.TestCase):
    def setUp(self):
        self.btc = {BOUNDARY - i * INTERVAL: candle(100) for i in range(1, LOOKBACK + 1)}
        self.spot = self.btc.copy()
        self.swap = self.btc.copy()
        self.spot[LAST] = candle(102, 200_000)
        self.swap[LAST] = candle(102, 150_000)

    def evaluate(self):
        return signals("ETH/USDT", self.spot, self.swap, self.btc, as_of=BOUNDARY)

    def test_completed_bars_only(self):
        candidate = self.evaluate()
        assert candidate is not None
        self.assertEqual(candidate.strategies, ("spot", "spot_confirmed"))
        for series in (self.spot, self.swap, self.btc):
            series[BOUNDARY] = candle(40, 100_000_000)
        self.assertEqual(self.evaluate(), candidate)

    def test_full_spot_catalog_needs_no_swap_but_cannot_claim_confirmation(self):
        candidate = signals("NEW/USDT", self.spot, None, self.btc, as_of=BOUNDARY)
        assert candidate is not None
        self.assertEqual(candidate.strategies, ("spot",))
        self.assertIsNone(candidate.basis_delta)
        self.assertIsNone(candidate.swap_multiple)
        self.assertIsNone(signals("NEW/USDT", self.spot, {}, self.btc, as_of=BOUNDARY))
        self.assertIsNone(signals("NEW/USDT", self.btc, None, self.btc, as_of=BOUNDARY))

    def test_swap_premium_or_volume_does_not_change_control(self):
        for final in (candle(103), candle(102, 300_000)):
            self.swap[LAST] = final
            result = self.evaluate()
            assert result is not None
            self.assertEqual(result.strategies, ("spot",))

    def test_discount_must_shrink_after_sharp_spot_decline(self):
        self.spot[LAST - INTERVAL] = candle(97)
        self.swap[LAST - INTERVAL] = candle(96.5)
        self.spot[LAST] = candle(98, 200_000)
        self.swap[LAST] = candle(98)
        result = self.evaluate()
        assert result is not None
        self.assertEqual(result.strategies, ("basis_recovery",))
        for price in (97, 99):
            self.swap[LAST] = candle(price)
            self.assertIsNone(self.evaluate())

    def test_missing_stale_and_invalid_bars(self):
        self.spot[LAST - 5 * INTERVAL] = candle(100, 0)
        self.assertIsNone(self.evaluate())
        self.spot[LAST - 5 * INTERVAL] = candle(100)
        del self.swap[LAST - 15 * INTERVAL]
        self.assertIsNone(self.evaluate())
        for value in (float("nan"), -1, float("inf")):
            with self.assertRaises(ValueError):
                candle(100, value)
        with self.assertRaises(ValueError):
            signals("ETH/USDT", self.spot, self.swap, self.btc, as_of=BOUNDARY + 1)

    def test_benchmark_can_qualify_by_absolute_momentum(self):
        result = signals("BTC/USDT", self.spot, self.swap, self.spot, as_of=BOUNDARY)
        assert result is not None
        self.assertIn("spot", result.strategies)
