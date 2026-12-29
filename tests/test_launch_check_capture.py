import unittest

from research_launch_check_capture import conditions, eligible, payoff


def quote():
    return {
        "entry_price": 100,
        "entry_cap": 3,
        "due": 4,
        "old_due": 7,
        "previous_min_close": 99.0,
        "previous_max_close": 103.9,
        "trigger_close": 104.0,
        "exit_trigger": "take",
        "old_exit_trigger": "stop",
        "net": -0.04,
        "old_net": -0.03,
    }


class Evidence(unittest.TestCase):
    def test_first_close_and_missing_entry(self):
        x = quote()
        self.assertTrue(conditions(x, 0))
        for field, value in [
            ("previous_max_close", 104.1),
            ("previous_min_close", 97.4),
            ("due", 8),
            ("trigger_close", 103.99),
            ("due", 3),
            ("entry_price", 0),
        ]:
            with self.assertRaises(ValueError):
                conditions({**x, field: value}, 0)
        missed = {
            **x,
            "due": 0,
            "old_due": 0,
            "entry_price": 0,
            "entry_cap": 0,
            "exit_trigger": "outside",
            "old_exit_trigger": "outside",
            "net": 0,
            "old_net": 0,
            "trigger_close": "",
            "previous_min_close": "",
            "previous_max_close": "",
        }
        self.assertFalse(conditions(missed, 0))
        with self.assertRaises(ValueError):
            conditions({**missed, "net": 0.03}, 0)

    def test_open_balances_and_new_reservations(self):
        ranked = [
            {"asset": k, "hourly_usdt": 100000, "expected_net": v}
            for k, v in zip("ABCDE", (0.12, 0.10, 0.04, 0.01, -0.01), strict=True)
        ]
        actual = eligible(ranked, "", 300, 250, 1000, {"A": 5}, {"C": 290})
        self.assertEqual(actual, {"B": 100, "D": 50})
        self.assertEqual(eligible(ranked, "", 300, 107, 1000, {}, {}), {})
        self.assertEqual(eligible(ranked, "", 300, 150, 1000, {}, {"A": 12}), {"A": 50})

    def test_control_matches_forecast_arithmetic(self):
        r = {
            "p_fill": 0.9,
            "p_win_if_filled": 0.5,
            "mean_gain": 0.1,
            "mean_loss": 0.04,
            "p_positive": 0.45,
            "expected_net": 0.027,
            "approved": 1,
        }
        payoff(r, "")
        with self.assertRaises(ValueError):
            payoff({**r, "p_positive": 0.5}, "")
