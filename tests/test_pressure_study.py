import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pressure_policy import DAY, MSK, STEP, WEEK
from research_pressure_data import DATA_START, Market
from research_pressure_study import study

T = DATA_START + WEEK - MSK
END = T + WEEK


def fake():
    n = (END - DATA_START) // 60
    minute = np.repeat([[100.0, 101, 99, 100.0, 100.0, 10000.0]], n, axis=0)
    five = minute[::5].copy()
    five[:, 4:] *= 5
    return Market(minute, five, np.ones(len(five), dtype=bool))


class StudyIntegration(unittest.TestCase):
    def test_two_markets_reconcile_even_with_no_pressure_entries(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            study({"BTC": fake(), "ETH": fake()}, (), out, start=T, end=END, workers=2)
            prediction = pd.read_csv(out / "forecasts.csv.gz")
            labels = pd.read_csv(out / "outcomes.csv.gz")
            self.assertEqual(len(prediction), 2 * WEEK // STEP)
            self.assertEqual(len(labels), len(prediction))
            self.assertNotIn("actual6h", prediction.columns)
            self.assertTrue((prediction.groupby("stamp").asset.nunique() == 2).all())
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["modes"]["primary"]["all_weeks_pass"])
            self.assertEqual(summary["modes"]["primary"]["end_nav"], 1000)
            self.assertEqual(summary["modes"]["primary"]["weeks"], 1)
            self.assertEqual(summary["modes"]["raw"]["trades"], 0)
            self.assertEqual(len(pd.read_csv(out / "primary" / "trades.csv")), 0)
            self.assertEqual(summary["controls"]["cash"]["return_pct"], 0)
            self.assertTrue((out / "hashes.json").is_file())

    def test_altered_test_tail_does_not_change_first_half_predictions(self):
        with tempfile.TemporaryDirectory() as root:
            old = Path(root) / "a"
            new = Path(root) / "b"
            data = {"BTC": fake(), "ETH": fake()}
            study(data, (), old, start=T, end=END, workers=1)
            for market in data.values():
                market.five[-DAY // 300 :, :4] *= 2
                market.minute[-DAY // 60 :, :4] *= 2
            study(data, (), new, start=T, end=END, workers=2)
            preds = [pd.read_csv(p / "forecasts.csv.gz") for p in (old, new)]
            left, right = [pd.DataFrame(p.loc[p.stamp < END - DAY]) for p in preds]
            pd.testing.assert_frame_equal(left, right)
            nav = [np.load(p / "primary" / "clock.npz")["nav"] for p in (old, new)]
            np.testing.assert_array_equal(nav[0][:-1440], nav[1][:-1440])
