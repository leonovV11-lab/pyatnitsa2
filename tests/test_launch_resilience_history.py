"""The three newly captured calendars have no shared warmup or testing rows."""

import tempfile
import unittest
from pathlib import Path

from research_launch_day_source import DAY, origin
from research_launch_okx_source import RANGES, TICK_MS, active, first_tick
from research_launch_resilience_history import calendar, collect, expected, sections


class Summer(unittest.TestCase):
    def test_complete_packet_clock_and_available_counts(self):
        stop = 0
        for k, counts in [
            ("S22", [116, 116, 117]),
            ("S23", [141, 142, 142]),
            ("S24", [171, 177, 179]),
        ]:
            label = sections(k)
            self.assertEqual(len(label), 3)
            warm, start, end = calendar(k)
            self.assertGreater(warm, stop)
            self.assertEqual([len(expected(x)) for x in label], counts)
            self.assertEqual(warm, start - 697 * 12)
            self.assertEqual(end, start + 50 * DAY)
            year = "20" + k[1:]
            self.assertEqual(
                (start, end), (origin(year + "-07-21"), origin(year + "-09-09"))
            )
            self.assertEqual(
                [RANGES[x] for x in label],
                [(warm, start), (start, start + 31 * DAY), (start + 31 * DAY, end)],
            )
            stop = end
        for key in ("T", "D"):
            warm, _, stop2 = calendar(key)
            self.assertGreater(warm, stop)
            self.assertRaises(ValueError, sections, key)
            stop = stop2
        self.assertRaises(ValueError, calendar, "S25")

    def test_continuous_market_start_has_precedence(self):
        for coin, ms in {
            "ARKM": 1723701600000,
            "BOME": 1723716000000,
            "DOGS": 1724673600000,
            "PIXEL": 1723708800000,
            "POL": 1725454800000,
        }.items():
            i = active()[coin]
            key = next(
                k
                for k in sections("S24")
                if RANGES[k][0] * TICK_MS <= ms < RANGES[k][1] * TICK_MS
            )
            self.assertEqual(first_tick(i, key), ms // TICK_MS)
        self.assertNotIn("POL", expected(sections("S24")[0]))
        self.assertNotIn("WLD", expected(sections("S23")[0]))

    def test_no_implicit_fetch_or_arbitrary_calendar(self):
        with tempfile.TemporaryDirectory() as dest:
            self.assertRaises(ValueError, collect, Path(dest), "D", True)
            self.assertRaises(ValueError, collect, Path(dest), "../S22")
            self.assertRaises(FileNotFoundError, collect, Path(dest), "S22")
            self.assertEqual(list(Path(dest).iterdir()), [])
