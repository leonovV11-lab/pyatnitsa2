import unittest

from research_rotation import rotation_candidate

NOW = 1800000000


def panel():
    data = {}
    for symbol, change in (("BTC/USDT", 0.5), ("SOL/USDT", 2.0), ("ETH/USDT", -0.5)):
        data[symbol] = {
            NOW - i * 300: (100, 103, 99, 100 + change if i <= 3 else 100, 200 if i <= 3 else 100)
            for i in range(1, 49)
        }
    return data


class RotationTests(unittest.TestCase):
    def test_closed_bars_only_and_one_leader(self):
        data = panel()
        expected, reason = rotation_candidate(data, as_of=NOW, round_trip_cost=0.007)
        self.assertEqual(reason, "")
        assert expected is not None
        self.assertEqual(expected["symbol"], "SOL/USDT")
        self.assertEqual(expected["volume_multiple"], 2)
        self.assertEqual(expected["rising"], 2)
        data["ETH/USDT"][NOW] = (110, 230, 100, 200, 2_000_000)
        self.assertEqual(rotation_candidate(data, as_of=NOW, round_trip_cost=0.007)[0], expected)

    def test_skip_on_missing_data_btc_decline_or_unconfirmed_volume(self):
        data = panel()
        del data["ETH/USDT"][NOW - 600]
        self.assertEqual(rotation_candidate(data, as_of=NOW, round_trip_cost=0.007)[1], "missing_panel")
        data = panel()
        data["BTC/USDT"] = data["ETH/USDT"]
        self.assertEqual(rotation_candidate(data, as_of=NOW, round_trip_cost=0.007)[1], "weak_breadth")
        data = panel()
        for i in (1, 2, 3):
            data["SOL/USDT"][NOW - 300 * i] = (100, 103, 99, 102, 100)
        self.assertEqual(rotation_candidate(data, as_of=NOW, round_trip_cost=0.007)[1], "no_volume_expansion")

    def test_momentum_must_exceed_costs_and_clock_must_be_aligned(self):
        self.assertEqual(rotation_candidate(panel(), as_of=NOW, round_trip_cost=0.012)[1], "insufficient_momentum")
        self.assertEqual(rotation_candidate(panel(), as_of=NOW + 60, round_trip_cost=0.007)[1], "invalid_request")
