"""No-network tests for the two extra historical catalogs."""

import unittest
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from research_launch_carry_source import (
    Archive,
    capture,
    catalog,
    extract,
    read_index,
    unpack,
)


def packet():
    t = 1796083200000000
    data = f"{t},20,23,20,21,10,{t + 299999999},211,2,5,105,0\n".encode()
    f = BytesIO()
    with ZipFile(f, "w") as z:
        z.writestr("TESTUSDT-5m-2026-12-01.csv", data)
    raw = f.getvalue()
    check = (sha256(raw).hexdigest() + "  TESTUSDT-5m-2026-12-01.zip\n").encode()
    item = Archive("TESTUSDT", "2026-12-01", len(raw), len(check))
    return item, check + raw


class SourceTests(unittest.TestCase):
    def test_archive_inventory_is_frozen(self):
        for tag, n, size in [("old", 870, 256815017), ("dec", 15106, 133165049)]:
            items = [item for section in catalog(tag).values() for item in section]
            self.assertEqual((len(items), sum(i.size for i in items)), (n, size))
            self.assertRaises(ValueError, read_index, tag, b"{}")
        self.assertRaises(ValueError, catalog, "../folder")

    def test_one_known_clock_and_bad_content(self):
        item, data = packet()
        self.assertIn("/daily/klines/TESTUSDT/5m/", item.url)
        check, body = next(unpack([item], data))
        slots, values, doc = extract(item, check, body)
        self.assertEqual(slots.tolist(), [0])
        np.testing.assert_equal(values[0], [20, 23, 20, 21, 10, 211, 2, 5, 105])
        self.assertEqual(doc["rows"], 1)
        for invalid in (data[:-1], data + b"x", data[:-1] + b"x"):
            with self.assertRaises(ValueError):
                list(unpack([item], invalid))
        for k in ("2026-12-29", "2026-12-00", "../../a", "2020-01"):
            self.assertRaises(ValueError, replace, item, period=k)
        self.assertRaises(ValueError, replace, item, symbol="../TESTUSDT")

    def test_short_and_shifted_legacy_intervals_are_never_snapped_to_grid(self):
        from research_launch_carry_source import complete

        t = 1514764800000

        def line(begin, delta):
            return f"{begin},20,23,20,21,10,{begin + delta},211,2,5,105,0\n".encode()

        good = line(t, 299999)
        short = line(t + 300000, 7810)
        shifted = line(t + 650009, 299999)
        final = line(t + 1200000, 299999)
        raw = good + short + shifted + final
        pin = [sha256(raw).hexdigest(), 2]
        selected, dropped = complete(raw, "2018-01", pin)
        self.assertEqual(selected, good + final)
        self.assertEqual(dropped, [[t + 300000, t + 307810], [t + 650009, t + 950008]])
        self.assertRaises(ValueError, complete, raw[:-1], "2018-01", pin)
        self.assertRaises(ValueError, complete, raw, "2018-01", [pin[0], 1])
        for other in (short + good, good + good, good + line(t + 20, 1002)):
            self.assertRaises(
                ValueError, complete, other, "2018-01", [sha256(other).hexdigest(), 1]
            )

    def test_approved_terminal_precision_preserves_gap(self):
        import research_launch_data as parser

        t = 1796687700000000
        body = f"{t},20,23,20,21,10,{t + 299999000},211,2,5,105,0\n".encode()
        g = (1796601600, 288)
        self.assertRaises(ValueError, parser._parse_grid, body, "2026-12", g)
        terminal = []
        slots, _ = parser._parse_grid(
            body, "2026-12", g, terminal=terminal, gap_after_end=True
        )
        self.assertEqual(terminal, [287])
        self.assertEqual(slots.tolist(), [287])
        self.assertRaises(
            ValueError,
            parser._parse_grid,
            body.replace(b"999000,", b"998999,"),
            "2026-12",
            g,
            gap_after_end=True,
        )

    def test_explicit_offline_and_no_overwrite(self):
        item, data = packet()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "chunk.bin"
            with self.assertRaises(FileNotFoundError):
                capture(p, [item], None, 1)
            self.assertFalse(p.exists())
            p.write_bytes(data)
            self.assertEqual(capture(p, [item], None, 1), data)
            p.write_bytes(b"invalid")
            self.assertRaises(ValueError, capture, p, [item], None, 1)
            self.assertEqual(p.read_bytes(), b"invalid")
