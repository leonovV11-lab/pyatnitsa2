"""V16/H cannot read training or price data from any later series."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_horizon_model import window
from research_launch_panel import WEEK, monday, weekfile
from research_launch_selection_history import (
    HISTORY,
    HOURS,
    price_marks,
    save_week,
    source,
)


class EarlierHistory(unittest.TestCase):
    def test_h_calendar_never_extends_the_standard_range(self):
        self.assertEqual(list(HISTORY), list(range(-129, -93)))
        self.assertEqual(list(HOURS), list(range(-113, -93)))
        self.assertEqual(monday(-105), "2022-12-26")
        self.assertEqual(monday(-93), "2023-03-20")
        self.assertEqual(list(window(-113)), list(range(-129, -114)))
        self.assertEqual(list(window(-94)), list(range(-121, -95)))
        for i in (-114, -93, -61):
            with self.assertRaises(ValueError):
                window(i)

    def test_quotes_predate_the_output_and_survive_a_new_reader(self):
        x = np.broadcast_to(
            np.array([10.0, 10.0, 10.0, 10.0, 1000.0, 10000.0, 70.0, 500.0, 5000.0]),
            (2 * WEEK, 2, 9),
        ).copy()
        names = ("BTCUSDT", "ETHUSDT")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = -113
            pin = save_week(root, w, names, np.arange(2), x, "source")
            mid = source(root, w, pin, "midnight")
            full = source(root, w, pin, "dense")
            self.assertEqual(len(mid[0]["tick"]), 10)
            self.assertEqual(len(full[0]["tick"]), 60)
            marks = price_marks(root, w, pin)
            np.testing.assert_array_equal(marks["marks"], x[WEEK:, :, 3])
            fn = root / "mark" / weekfile(w)
            fn.write_bytes(fn.read_bytes() + b"0")
            with self.assertRaises(ValueError):
                price_marks(root, w, pin)

    def test_warmup_has_only_midnight_rows(self):
        x = np.broadcast_to(
            np.array([10.0, 10.0, 10.0, 10.0, 1000.0, 10000.0, 70.0, 500.0, 5000.0]),
            (2 * WEEK, 2, 9),
        ).copy()
        with TemporaryDirectory() as tmp:
            pin = save_week(
                Path(tmp), -129, ("BTCUSDT", "ETHUSDT"), np.arange(2), x, "source"
            )
            self.assertNotIn("dense", pin)
            self.assertEqual(pin["midnight"]["rows"], 10)
