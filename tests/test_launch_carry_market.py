"""Contiguous MSK boundaries and delisting tests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_carry_market import SAMPLES, chunks, sources, stream
from research_launch_carry_rank import HOURS, WINDOW
from research_launch_day_source import origin


class Market(unittest.TestCase):
    def test_exact_preceding_hour_and_labels_at_boundaries(self):
        for k, n, m0, m1 in (
            ("Y", 365, "2017-12", "2018-12"),
            ("Z", 365, "2018-12", "2019-12"),
            ("R", 183, "2026-05", "2026-11"),
            ("D", 28, "2026-11", "2026-12-28"),
        ):
            span = SAMPLES[k]
            z = sources(k)
            self.assertEqual((span.stop - span.start) // 288, n)
            self.assertEqual(span.warm + HOURS * WINDOW, span.start)
            self.assertEqual((next(iter(z)), next(reversed(z))), (m0, m1))
            self.assertIn("BTCUSDT", [f.symbol for f in z[m0]])
        self.assertEqual(SAMPLES["D"].start, origin("2026-12-01"))
        self.assertRaises(ValueError, sources, "other")

    def test_disappearing_symbols_are_kept_as_gaps(self):
        a = (0, ("A", "B"), np.ones((24, 2, 9)))
        b = (24, ("B", "C"), np.full((24, 2, 9), 2.0))
        t = list(stream(iter([a, b]), ("A", "B", "C"), 12, 36))
        self.assertEqual([k for k, _ in t], [12, 24])
        self.assertTrue(np.isnan(t[0][1][:, 2]).all())
        self.assertTrue(np.isnan(t[1][1][:, 0]).all())
        self.assertEqual(t[1][1][1, 1, 3], 2.0)
        for invalid in ([a, a], [b, a], [a], [a, (36, b[1], b[2])]):
            with self.assertRaises(ValueError):
                list(stream(iter(invalid), ("A", "B", "C"), 12, 36))

    def test_missing_packet_does_not_download_or_simulate(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                next(chunks(sources("Y"), directory, None, {}))
            self.assertEqual(list(directory.iterdir()), [])
