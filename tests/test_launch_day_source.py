"""Focused tests of daily replay source boundaries. No internet required."""

from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

import research_launch_data as raw
from research_launch_day_source import (
    SERIES,
    Item,
    blocks,
    calendar,
    decode,
    index,
    load_file,
    metadata,
    origin,
)


def quoted(t):
    data = f"{t},2,2,2,2,1,{t + 299999},2,1,1,2,0\n".encode()
    f = io.BytesIO()
    name = "BTCUSDT-5m-2023-04.zip"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr(name[:-3] + "csv", data)
    packed = f.getvalue()
    c = (hashlib.sha256(packed).hexdigest() + "  " + name + "\n").encode()
    return Item("BTCUSDT", "2023-04", len(packed), len(c)), c, packed


class DailySource(unittest.TestCase):
    def test_catalog_and_frozen_dates(self):
        self.assertEqual(
            {k: (s.quote, s.days) for k, s in SERIES.items()},
            {"I": ("USDT", 184), "T": ("USDT", 183), "Q": ("USDC", 183)},
        )
        self.assertEqual(origin("2023-05-01") % 288, 252)
        for k, count in (("I", 3209), ("T", 4316), ("Q", 2515)):
            mm = index(k)
            self.assertEqual(sum(len(group) for group in mm.values()), count)
            self.assertEqual(len(mm), 9)
            self.assertEqual(
                origin(SERIES[k].stop) - origin(SERIES[k].start), SERIES[k].days * 288
            )
        with self.assertRaises(ValueError):
            index("unknown")
        self.assertRaises(ValueError, raw._months, "2023-04", "2023-05")

    def test_separate_calendars(self):
        for month in ("2023-04", "2023-10"):
            self.assertRaises(ValueError, raw._calendar, month)
            self.assertEqual(calendar(month), raw._utc_grid(month))
        self.assertRaises(ValueError, calendar, "2023-11")
        self.assertRaises(ValueError, calendar, "2024-09")
        self.assertEqual(raw._calendar("2023-03"), calendar("2023-03"))

    def test_checks_before_numerical_ingest(self):
        item, c, b = quoted(1680307200000)
        slots, v, log = decode(item, c, b)
        self.assertEqual(list(slots), [0])
        self.assertEqual(v.shape, (1, 9))
        self.assertEqual(log["rows"], 1)
        self.assertEqual(log["sha256"], hashlib.sha256(b).hexdigest())
        with self.assertRaises(ValueError):
            decode(item, c, b[:-1] + b"0")
        with self.assertRaises(ValueError):
            decode(item, c.replace(b"BTC", b"LTC"), b)
        with self.assertRaises(ValueError):
            decode(*quoted(1680307200001))

    def test_names_and_paths(self):
        for s in [
            "..",
            "../../BTCUSDT",
            "ABC.USDT",
            "USDC",
            "AUSDC/FOO",
            "AUX",
            "ABCUSD",
        ]:
            with self.assertRaises(ValueError):
                Item(s, "2023-04", 100, 87)
        item, c, b = quoted(1680307200000)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertRaises(FileNotFoundError, load_file, item, p, None)
            (p / item.name).write_bytes(b)
            (p / (item.name + ".CHECKSUM")).write_bytes(c)
            self.assertEqual(load_file(item, p, None), (c, b))
            (p / item.name).write_bytes(b + b)
            self.assertRaises(ValueError, load_file, item, p, None)

    def test_month_crossing_and_calendar(self):
        a = origin("2023-05-01")
        before = np.ones((324, 1, 9))
        after = np.full((288, 2, 9), 4.0)
        data = [
            (a - 288, ("AAAUSDT",), before),
            (a + 36, ("AAAUSDT", "BBBUSDT"), after),
        ]
        out = list(blocks(data, a, a + 288))
        self.assertEqual([i for i, *_ in out], list(range(a, a + 288, 36)))
        self.assertEqual(out[0][2].shape[0], 288)
        self.assertTrue((out[0][3][:, 0] == 1).all())
        self.assertTrue((out[1][3][:, 0] == 4).all())
        self.assertTrue(np.isnan(out[1][2][:, 1]).all())
        self.assertTrue((out[2][2][-36:, 1] == 4).all())
        with self.assertRaises(ValueError):
            list(blocks(data[:1], a, a + 288))
        with self.assertRaises(ValueError):
            list(
                blocks(
                    [
                        (a - 288, ("AAAUSDT",), before),
                        (a + 37, ("AAAUSDT", "BBBUSDT"), after),
                    ],
                    a,
                    a + 288,
                )
            )

    def test_untrusted_index_rejected(self):
        with self.assertRaises(ValueError):
            metadata(b"{}")
        with self.assertRaises(ValueError):
            Item("BTCUSDC", "2026-99", 50, 35)
