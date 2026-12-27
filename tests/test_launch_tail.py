import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import research_launch_tail as tail


class ExtraTests(unittest.TestCase):
    def test_align_by_symbol_keep_new_and_stopped_tickers(self):
        nov = (("A", "C"), np.ones((4, 2, 9)))
        dec = (("A", "B"), np.array([[[3.0] * 9, [5.0] * 9]] * 6))
        extras = (("Z",), np.full((6, 1, 9), 7.0))
        names = ("A", "B", "C", "D", "Z")
        ids, x = tail.window(names, nov, dec, extras, -2, 5)
        np.testing.assert_equal(ids, [0, 1, 2, 4])
        np.testing.assert_equal(x[:, 0, 3], [1, 1, 3, 3, 3])
        np.testing.assert_equal(x[:, 1, 3], [np.nan, np.nan, 5, 5, 5])
        np.testing.assert_equal(x[:, 2, 3], [1, 1, np.nan, np.nan, np.nan])
        np.testing.assert_equal(x[:, 3, 3], [np.nan, np.nan, 7, 7, 7])
        self.assertRaises(ValueError, tail.window, names, nov, dec, extras, 5, 2)
        self.assertRaises(ValueError, tail.window, names, nov, dec, dec, -2, 5)
        self.assertRaises(ValueError, tail.window, names[:-1], nov, dec, extras, 0, 5)

    def test_tail_never_changes_initial_calendar(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            src = p / "old"
            dest = p / "new"
            src.write_bytes(b"test")
            tail.copy(src, dest)
            self.assertEqual(dest.read_bytes(), b"test")
            tail.copy(src, dest)
            dest.write_bytes(b"other")
            self.assertRaises(ValueError, tail.copy, src, dest)
            self.assertEqual(src.read_bytes(), b"test")

    def test_lag_has_previous_snapshot_at_boundary(self):
        a = {"old": np.array([[1.0, 3.0], [5.0, 7.0]])}
        b = {"old": np.array([[4.0, 2.0], [2.0, 9.0], [7.0, 8.0]])}
        joined = tail.join(a, b)
        np.testing.assert_equal(joined["old"][2], [4.0, 2.0])
        self.assertRaises(ValueError, tail.join, b, {"wrong": np.ones((3, 2))})
        self.assertRaises(ValueError, tail.join, b, {"old": np.ones((3, 3))})

    def test_compatible_rebuilds_compare_array_values_not_context_strings(self):
        z = {"train": np.arange(2), "asset": np.array([1.0]), "context": "a"}
        tail.require_equal(z, {**z, "context": "b"})
        self.assertRaises(
            AssertionError, tail.require_equal, z, {**z, "asset": np.array([1.01])}
        )
        self.assertRaises(AssertionError, tail.require_equal, z, {**z, "extra": 0})
