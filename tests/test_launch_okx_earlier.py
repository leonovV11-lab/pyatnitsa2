"""Earlier packets cannot be mislabelled, recycled or used beyond their date."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
from test_launch_okx_source import candle, response

from research_launch_day_source import DAY, origin
from research_launch_okx_capture import capture, parameters
from research_launch_okx_earlier import calendar, insert
from research_launch_okx_source import (
    RANGES,
    START,
    WARM,
    active,
    decode,
    first_tick,
    prepare,
)


class CalendarTest(unittest.TestCase):
    def test_trades_start_at_continuous_session_not_auction(self):
        pairs = active()
        for symbol, section, ts in [
            ("STRN", "O", 1796817600000),
            ("AERO", "B", 1794405600000),
            ("CT", "A", 1790762400000),
            ("XDP", "A", 1790600400000),
        ]:
            self.assertEqual(first_tick(pairs[symbol], section) * 300000, ts)
        self.assertEqual(pairs["STRN"].first * 300000, 1796817600000)
        self.assertRaises(
            ValueError, parameters, pairs["STRN"], 1796817600000 // 300000
        )

    def test_dates_and_incomplete_listings(self):
        self.assertEqual(
            calendar("A"), (WARM - 56 * DAY, origin("2026-10-20"), origin("2026-11-17"))
        )
        self.assertEqual(calendar("B"), (WARM - 28 * DAY, origin("2026-11-17"), START))
        self.assertRaises(ValueError, calendar, "O")
        for label, total in (("A", 284), ("B", 285), ("O", 286)):
            self.assertEqual(
                sum(first_tick(i, label) < RANGES[label][1] for i in active().values()),
                total,
            )

    def test_shifted_clock_never_accepts_a_later_packet(self):
        i = active()["BTC"]
        l, r = RANGES["B"]
        f = Mock()
        f.read.return_value = response([candle(r - 1), candle(l)])
        with TemporaryDirectory() as temp:
            rec = capture(Path(temp), i, f, "B")
            self.assertEqual(rec["first"], l)
            self.assertEqual(rec["stop"], r)
            self.assertEqual(rec["missing"], 28 * DAY - 2)
            self.assertRaises(ValueError, capture, Path(temp), i, None, "A")
            self.assertRaises(ValueError, capture, Path(temp), i, None, "O")
        self.assertRaises(ValueError, parameters, i, WARM + 1, "B")
        self.assertRaises(ValueError, parameters, active()["STRN"], r, "B")
        self.assertRaises(
            ValueError, decode, i, prepare(i, [response([candle(r), candle(l)])]), "B"
        )

    def test_join_cuts_off_unseen_days_and_never_backfills(self):
        z = np.full((8, 2, 7), np.nan)
        s = np.array([0, 1, 2, 6])
        q = np.arange(len(s) * 9).reshape(len(s), 9)
        self.assertEqual(insert(z, 1, 6, s, q), 2)
        self.assertEqual(z[7, 1, 0], 9)
        self.assertTrue(np.isnan(z[:6, 1]).all())
        self.assertRaises(ValueError, insert, z, 1, 6, s, q)
        self.assertRaises(ValueError, insert, z, 0, -2, s, q)
