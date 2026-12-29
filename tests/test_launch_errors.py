"""Counterfactual attribution is strictly post-trade and reconciles to portfolio PnL."""

import unittest

from research_launch_errors import aggregate, effects


class Attribution(unittest.TestCase):
    def row(self, **kwargs):
        return dict(
            {
                "reserved": 100,
                "p_fill": 0.8,
                "p_win_if_filled": 0.6,
                "mean_gain": 0.05,
                "mean_loss": 0.025,
                "p_positive": 0.48,
                "expected_net": 0.016,
                "signal": 1,
                "bought": 1,
                "pnl": 3.0,
                "filled_model": 1,
                "net": 0.03,
            },
            **kwargs,
        )

    def test_capture_entry_capacity_and_calendar(self):
        from research_launch_errors import spans_for

        self.assertEqual(spans_for(17, "both"), [52, 100, -105])
        self.assertEqual(spans_for(15, "both"), [0, 52, 100, -43])
        self.assertEqual(spans_for(17, "transfer"), [-105])
        t = self.row(entry_cap=0.12)
        previous = effects(t)
        del t["filled_model"]
        self.assertEqual(previous, effects(t))
        for amount in (0, -0.01, float("nan")):
            with self.assertRaises(ValueError):
                effects({**t, "entry_cap": amount})

    def test_cash_bridge_on_gain(self):
        r = effects(self.row())
        self.assertAlmostEqual(r["estimate"], 1.6)
        self.assertAlmostEqual(r["fill"], 0.4)
        self.assertAlmostEqual(r["win_probability"], 3.0)
        self.assertAlmostEqual(r["gain_size"], -2.0)
        self.assertEqual(r["loss_size"], 0.0)
        self.assertEqual(r["settled"], 3.0)
        self.assertAlmostEqual(r["size_effect"], 0.0)

    def test_missed_buy_and_zero_are_different(self):
        a = effects(self.row(bought=0, pnl=0, filled_model=0, net=0))
        b = effects(self.row(pnl=0, net=0))
        self.assertAlmostEqual(a["fill"], -1.6)
        self.assertAlmostEqual(a["win_probability"], 0.0)
        self.assertAlmostEqual(b["loss_size"], 2.5)
        self.assertAlmostEqual(b["win_probability"], -4.5)
        self.assertAlmostEqual(b["bridge_error"], 0.0)

    def test_loss_and_smaller_budget(self):
        a = effects(self.row(reserved=50, pnl=-3.0, net=-0.04))
        self.assertAlmostEqual(a["loss_size"], -1.75)
        self.assertAlmostEqual(a["size_effect"], -1.0)
        self.assertAlmostEqual(a["bridge_error"], 0.0)
        b = effects(self.row(reserved=50, pnl=2.0, net=-0.04))
        self.assertAlmostEqual(b["size_effect"], 4.0)
        self.assertAlmostEqual(b["bridge_error"], 0.0)

    def test_consistent_denominators(self):
        rows = [
            effects(self.row()),
            effects(self.row(pnl=-3.0, net=-0.03)),
            effects(self.row(bought=0, pnl=0, filled_model=0, net=0)),
        ]
        r = aggregate(rows)
        self.assertEqual(r["purchases"], 2)
        self.assertAlmostEqual(r["estimate"], 4.8)
        self.assertAlmostEqual(r["p_win_bought"], 0.6)
        self.assertAlmostEqual(r["wins_bought"], 0.5)
        self.assertAlmostEqual(r["p_positive_signal"], 0.48)
        self.assertAlmostEqual(r["wins_signal"], 1 / 3)
        self.assertIsNone(aggregate([])["p_win_bought"])
        self.assertAlmostEqual(r["settled"], 0.0)
        self.assertAlmostEqual(r["bridge_error"], 0.0)

    def test_reject_bad_inputs(self):
        for bad in (
            {"p_positive": 0.8},
            {"net": -2},
            {"bought": 0},
            {"mean_loss": -1.0},
            {"expected_net": float("nan")},
            {"pnl": -110},
            {"filled_model": 0},
            {"signal": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                effects(self.row(**bad))
