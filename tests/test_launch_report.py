import unittest

import numpy as np

from research_launch_report import ledger, sequences


class IndependentReport(unittest.TestCase):
    def test_no_refilling_weekly_capital_and_two_separate_thresholds(self):
        a = np.linspace(1000, 700, 2017)
        b = np.linspace(700, 740, 2017)
        d = sequences(np.r_[a, b[1:]], 2)
        self.assertEqual(d["target_weeks"], 1)
        self.assertEqual(d["fixed_target_weeks"], 0)
        self.assertAlmostEqual(d["return"], -0.26)
        self.assertAlmostEqual(d["drawdown"], -0.30)
        self.assertAlmostEqual(d["best"], 40 / 700)

    def test_partial_cannot_be_counted_as_a_week(self):
        d = sequences(np.linspace(1000, 1300, 1729), 0)
        self.assertEqual((d["target_weeks"], d["fixed_target_weeks"]), (0, 0))
        self.assertEqual(d["weeks"], 0)
        for curve in (np.ones(2016) * 1000, np.ones(2017) * 990, np.full(2017, np.nan)):
            with self.assertRaises(ValueError):
                sequences(curve, 1)

    def test_journal_inspects_each_trade_and_distinguishes_skips(self):
        a = {
            "asset": "A",
            "tick": 1,
            "status": "bought",
            "budget": 100,
            "cost": 90,
            "units": 1,
            "buy": 89,
        }
        o = [a, {**a, "asset": "B", "status": "outside"}]
        tr = [
            {
                **a,
                "gross": 15.0,
                "fees": 2.0,
                "impact": 1.0,
                "pnl": 12.0,
                "net": 12 / 90,
            }
        ]
        res = ledger(o, tr, 1012.0)
        self.assertEqual(
            (res["signals"], res["trades"], res["winning_trades"]), (2, 1, 1)
        )
        self.assertAlmostEqual(res["spent"], 90)
        tr[0]["fees"] = 1.0
        with self.assertRaises(ValueError):
            ledger(o, tr, 1012.0)
        with self.assertRaises(ValueError):
            ledger(o, [], 1000.0)

    def test_selection_report_has_its_own_dates(self):
        from research_launch_report import groups

        expected = [
            ("H", "selection16/result_-105"),
            ("B", "selection16/result_52"),
            ("C", "selection16/result_100"),
        ]
        self.assertEqual(
            [
                (period, folder)
                for version, period, folder, _ in groups()
                if version == "V16"
            ],
            expected,
        )

    def test_new_exit_studies_are_not_pooled_or_filtered(self):
        from research_launch_report import groups

        entries = [
            (period, folder)
            for version, period, folder, _ in groups()
            if version == "V17"
        ]
        self.assertEqual(
            entries,
            [
                ("H", "capture17/result_-105"),
                ("B", "capture17/result_52"),
                ("C", "capture17/result_100"),
            ],
        )

    def test_inactive_portfolio_preserved(self):
        d = sequences(np.full(2017, 1000.0), 1)
        self.assertEqual(d["flat_weeks"], 1)
        self.assertEqual(d["target_weeks"], 0)
        self.assertEqual(ledger([], [], 1000)["pnl"], 0.0)
