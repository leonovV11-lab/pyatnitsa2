import csv
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import research_launch_study as s
from research_launch_model import (
    ARMS,
    assessment,
    combine,
    inputs,
    labeled,
    transform,
    validation,
)
from research_launch_panel import LENGTH, WEEK, build_week, save_week


def make(n=6):
    x = np.empty((LENGTH, n, 9))
    x[:] = [100, 100.2, 99.5, 100, 100, 10000, 100, 50, 5000]
    x[WEEK + 20 : WEEK + 25, 0, :4] = 105.0
    ids = np.arange(n)
    return x, ids, build_week(x, ids, n)


class StudyTest(unittest.TestCase):
    def test_gzip_is_reproducible_and_masked(self):
        with TemporaryDirectory() as d:
            a, b = Path(d) / "a.gz", Path(d) / "b.gz"
            for p in (a, b):
                with s.compressed(p) as f:
                    f.writerow(["abc", "def"])
                    f.writerow(["1", "2"])
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with gzip.open(a, "rt") as f:
                self.assertEqual(len(list(csv.reader(f))), 2)

    def test_end_to_end_frozen_outputs_and_stress(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            x, ids, rows = make()
            names = [f"A{i}USDT" for i in ids]
            for w in [-5, -4, -3, -2, 0]:
                save_week(root, w, names, ids, x, rows)
            obs = inputs(rows)
            heads = np.full((len(obs["tick"]), 4), 0.25)
            heads[:, 2:] = 0.01
            estimate = combine(obs, heads)
            cal = {u: assessment(labeled(rows), estimate) for u in validation(0)}
            fit = transform(obs, heads, cal, 0)
            fit["approved"][:] = True
            with patch.object(s, "load_predictions", return_value=fit):
                result = s.study(root, root, root / "results", 0, 1)
            out = root / "results"
            stored = json.loads((out / "summary.json").read_text("utf8"))
            self.assertEqual(stored["accounts"], result["accounts"])
            self.assertEqual(set(stored["accounts"]), set(s.POLICIES))
            self.assertGreater(stored["accounts"]["full"]["trades"], 0)
            self.assertLess(
                stored["accounts"]["stress"]["final"],
                stored["accounts"]["full"]["final"],
            )
            with gzip.open(out / "forecasts.csv.gz", "rt", encoding="utf8") as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data), int(rows["eligible"].sum()))
            self.assertEqual(
                sum(z["scored"] == "1" for z in data),
                stored["models"]["full"]["all"]["n"],
            )
            self.assertTrue(all(z["net"] == "" for z in data if z["scored"] == "0"))
            self.assertGreater(sum(z["scored"] == "0" for z in data), 0)
            self.assertEqual(len(stored["models"]), len(ARMS))
            self.assertEqual(
                stored["accounts"]["full"]["signals"],
                sum(z["signal"] == "1" for z in data),
            )
            with (out / "weeks.csv").open(encoding="utf8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), len(s.POLICIES))

    def test_failed_and_unseen_first_period(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            for start, stop in [(0, 0), (-1, 4), (0, 101)]:
                with self.assertRaises(ValueError):
                    s.study(path, path, path, start, stop)
