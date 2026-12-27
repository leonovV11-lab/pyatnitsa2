import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import research_launch_release as ext


class TailTests(unittest.TestCase):
    def test_market_clock_cutoff_decimal_and_reconciliation(self):
        t = ext.epoch("2026-12-17")
        start = "<table><tr><th>Date</th><th>U</th><th>V</th><th>Total</th></tr>"
        row = "<tr><td>17 Dec 2026</td><td>(12.1)</td><td>3</td><td>(9.1)</td></tr>"

        def parse(s):
            return ext.sessions((start + s + "</table>").encode(), ["U", "V"])

        self.assertEqual(parse(row), {t - 10800: -9.1})
        with self.assertRaises(ValueError):
            parse(row + row)
        with self.assertRaises(ValueError):
            parse(row.replace("(9.1)", "(9.2)"))
        with self.assertRaises(ValueError):
            parse(row.replace("(12.1)", "oops"))

    def test_hourly_index_monotonic_and_not_live(self):
        start = ext.epoch("2026-12-01")
        a = [start * 1000, 21, 23, 15, 20]
        b = [(start + 3600) * 1000, 21, 24, 17, 22]
        for records in (
            [b, a],
            [a, a],
            [[start * 1000, 3, 4, 5, 6]],
            [[start * 1000 + 1, 21, 23, 15, 20]],
        ):
            with self.assertRaises(ValueError):
                ext.decode_index(records, start, start + 7200)
        np.testing.assert_equal(
            ext.decode_index([a, b], start, start + 7200), [20.0, 22.0]
        )
        np.testing.assert_equal(
            ext.decode_index([b], start, start + 7200), [np.nan, 22.0]
        )

    def test_join_requires_identical_old_values(self):
        t = np.array([1, 2, 3])
        x = np.array([2.0, np.nan, 10.0])
        new_t = np.array([2, 3, 4, 5])
        old, extra = ext.splice(t, x, new_t, np.array([np.nan, 10.0, 7.0, 8.0]), 1)
        np.testing.assert_equal(old, np.arange(1, 6))
        np.testing.assert_equal(extra, [2.0, np.nan, 10.0, 7.0, 8.0])
        for values in ([1.0, 10.0, 7.0, 8.0], [np.nan, 11.0, 7.0, 8.0]):
            self.assertRaises(ValueError, ext.splice, t, x, new_t, np.array(values), 1)
        self.assertRaises(
            ValueError, ext.splice, t, x, new_t + 4, np.array([1.0, 2.0, 3.0, 4.0]), 1
        )

    def test_same_date_extension_cannot_hide_a_revised_daily_chart(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            a = path / "a.csv"
            b = path / "b.csv"
            a.write_text("observation_date,test\n2026-11-30,1\n", encoding="utf8")
            b.write_text(a.read_text("utf8") + "2026-12-01,2\n", encoding="utf8")
            self.assertEqual(ext.agreement(a, b), 1)
            b.write_text("observation_date,test\n2026-11-30,1.1\n", encoding="utf8")
            self.assertRaises(ValueError, ext.agreement, a, b)

    def test_timestamp_of_session(self):
        self.assertEqual(
            ext.epoch("2026-12-01"), int(datetime(2026, 12, 1, tzinfo=UTC).timestamp())
        )
