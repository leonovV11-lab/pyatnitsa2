import unittest

import numpy as np
import pandas as pd

from research_pressure_book import Book, Mode
from research_pressure_data import END, START
from research_pressure_metrics import calibration, max_run, quality, summarize


class MetricTests(unittest.TestCase):
    def test_empty_and_exact_boundaries(self):
        self.assertEqual(calibration([], []), [])
        self.assertEqual(max_run([0, 1, 1, 0, 1, 1, 1]), 3)
        self.assertEqual(max_run([]), 0)
        self.assertEqual(
            [x["n"] for x in calibration([0.0, 0.2, 0.5, 1.0], [1, 0, 1, 0])], [1] * 4
        )
        self.assertRaises(ValueError, calibration, [1.1], [1])

    def test_no_win_inference_from_price_rise(self):
        data = pd.DataFrame(
            {
                "stamp": [0, 0, 1800, 1800],
                "asset": ["A", "B"] * 2,
                "p_up": [0.8, 0.3, 0.8, 0.3],
                "q10": [-0.5] * 4,
                "q90": [0.5] * 4,
                "q50": [0] * 4,
                "actual6h": [0.002, -0.001, 0.005, -0.002],
                "p_win": [0.5] * 4,
                "net": [-0.009, -0.007, -0.002, -0.003],
                "mean": [0.004] * 4,
                "p_stop": [0.2] * 4,
                "stop": [True, False, False, False],
                "p_tp1": [0.2] * 4,
                "p_tp2": [0.05] * 4,
                "tp1": [False] * 4,
                "tp2": [False] * 4,
            }
        )
        q = quality(data)
        self.assertEqual(q["price"]["observed"], 0.5)
        self.assertEqual(q["trade"]["observed"], 0)
        self.assertAlmostEqual(q["trade"]["brier"], 0.25)
        self.assertAlmostEqual(q["price"]["interval_coverage"], 1.0)
        self.assertIsNone(quality(data.iloc[:0])["price"])
        self.assertIsNone(quality(data.iloc[:0])["trade"])

    def test_all_idle_in_denominator(self):
        book = Book({}, Mode("primary"), START, END)
        book.advance(END)
        book.finish()
        s = summarize(book)
        self.assertTrue(np.isfinite(s["return_pct"]))
        self.assertEqual(s["weeks"], 52)
        self.assertEqual(s["idle_run"], 52)
        self.assertEqual(s["wins_5pct"], 0)
        self.assertIsNone(s["win_rate"])
