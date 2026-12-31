"""Only complete UTC+8 five-minute bars can enter the V26 market panel."""

from __future__ import annotations

import hashlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from research_launch_universe_source import begin_ms, dates, parse, read_archive

HEADER = (
    b"instrument_name,open,high,low,close,vol,vol_ccy,vol_quote,open_time,confirm\r\n"
)
DATE = "2025-06-01"


def candle(i, pair="LDO-USDT", clock=1748707200000, confirm=1, vol=2.0, quote=None):
    q = vol * (100 + i) if quote is None else quote
    return f"{pair},{100 + i},{101 + i},{99 + i},{100 + i},{vol},{q},{q},{clock + 60000 * i},{confirm}\r\n".encode()


def parse_rows(lines):
    return parse(io.BytesIO(HEADER + b"".join(lines)), DATE, 3)


class Source(unittest.TestCase):
    def test_only_prints_determine_ohlc_when_the_bar_traded(self):
        rows = [candle(i, vol=2 if i in (1, 3) else 0) for i in range(5)]
        # A stale price inside the interval must not distort the low.
        rows[2] = rows[2].replace(b",102,103,101,102,", b",22,22,22,22,")
        _, b, info = parse_rows(rows)
        np.testing.assert_array_equal(b[0, 0], [101, 104, 100, 103, 4, 408])
        self.assertEqual((info["complete"], info["active"]), (1, 1))
        _, old, _ = parse(io.BytesIO(HEADER + b"".join(rows)), DATE, 2, traded=False)
        np.testing.assert_array_equal(old[0, 0], [100, 105, 22, 104, 4, 408])

    def test_single_print_last_minute_and_missing_slot(self):
        rows = [candle(i, vol=2 if i == 4 else 0) for i in range(5)]
        _, b, _ = parse_rows(rows[::-1])
        np.testing.assert_array_equal(b[0, 0], [104, 105, 103, 104, 2, 208])
        _, broken, _ = parse_rows(rows[1:])
        self.assertTrue(np.isnan(broken[0, 0]).all())

    def test_clock_and_exact_boundaries(self):
        d = dates()
        self.assertEqual((len(d), d[0], d[-1]), (396, DATE, "2026-07-01"))
        self.assertEqual(begin_ms(DATE), 1748707200000)
        self.assertEqual(begin_ms(d[1]) - begin_ms(d[0]), 86400000)
        self.assertRaises(ValueError, begin_ms, "2025-06-01/..")
        self.assertRaises(ValueError, parse, io.BytesIO(b"other\n"), DATE)

    def test_minute_grouping_across_chunks_and_symbol_order(self):
        lines = [candle(i) for i in range(5)]
        lines.extend(candle(i, "ALT-USDT", vol=0) for i in range(1435, 1440))
        lines.append(candle(7, "LDO-USD"))
        names, b, info = parse_rows(lines)
        self.assertEqual(list(names), ["ALT-USDT", "LDO-USDT"])
        self.assertEqual(b.shape, (288, 2, 6))
        np.testing.assert_array_equal(b[0, 1], [100, 105, 99, 104, 10, 1020])
        np.testing.assert_array_equal(b[-1, 0], [1535, 1540, 1534, 1539, 0, 0])
        self.assertTrue(np.isnan(b[0, 0]).all())
        self.assertEqual(
            (info["spot_minutes"], info["minutes"], info["complete"], info["active"]),
            (11, 10, 2, 1),
        )

    def test_incomplete_or_unconfirmed_is_not_an_inactive_quote(self):
        for lines, n in (
            ([candle(i) for i in (0, 1, 2, 4)], 0),
            ([candle(i, confirm=int(i != 3)) for i in range(5)], 1),
        ):
            _, b, info = parse_rows(lines)
            self.assertEqual(info["unconfirmed"], n)
            self.assertEqual(info["complete"], 0)
            self.assertTrue(np.isnan(b).all())

    def test_ambiguous_or_corrupt_rows_abort(self):
        for rows in (
            [candle(1), candle(1)],
            [candle(-1)],
            [candle(1440)],
            [candle(0, clock=1748707200001)],
            [candle(0, confirm=2)],
            [candle(0, quote=1900)],
            [candle(0, vol=-10)],
            [candle(0).replace(b",101,", b",97,")],
            [candle(0).replace(b",99,", b",NaN,")],
            [candle(0).replace(b",100,", b",,")],
            [candle(0).replace(b",200.0,", b",999.0,", 1)],
            [candle(0, pair="../BTC-USDT")],
            [candle(0, pair="BTC-USD")],
        ):
            with self.subTest(rows=rows):
                self.assertRaises(ValueError, parse_rows, rows)

    def test_only_the_two_exact_inconsistent_source_minutes_are_quarantined(self):
        for tag, name, clock, px, vol, q in (
            ("2026-05-21", "MEGA-USDT", 1779330120000, "0.0849", "313.08", "26.567969"),
            (
                "2026-06-29",
                "AVNT-USDT",
                1782705660000,
                "0.0934",
                "3562.886",
                "332.9160678",
            ),
        ):
            raw = f"{name},{px},{px},{px},{px},{vol},{q},{q},{clock},1\r\n".encode()
            base = clock // 300000 * 300000
            lines = [candle(j, name, base) for j in range(10)]
            lines[(clock - base) // 60000] = raw
            _, bars, counts = parse(io.BytesIO(HEADER + b"".join(lines)), tag, 2)
            k = (base - begin_ms(tag)) // 300000
            self.assertTrue(np.isnan(bars[k, 0, :]).all())
            self.assertTrue(np.isfinite(bars[k + 1, 0, :]).all())
            self.assertEqual(
                (
                    counts["quarantined"],
                    counts["unconfirmed"],
                    counts["minutes"],
                    counts["complete"],
                ),
                (1, 0, 10, 1),
            )
            for corrupt in (
                raw.replace(name.encode(), b"OTHER-USDT"),
                raw.replace(q.encode(), b"900.8"),
                raw.replace(str(clock).encode(), str(clock + 60000).encode()),
                raw + raw,
            ):
                self.assertRaises(ValueError, parse, io.BytesIO(HEADER + corrupt), tag)

    def test_zip_must_match_member_day_and_pins(self):
        raw = HEADER + b"".join(candle(i) for i in range(5))
        name = "allspot-candlesticks-" + DATE + ".csv"
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.zip"

            def emit(member):
                with ZipFile(p, "w", compression=ZIP_DEFLATED) as z:
                    z.writestr(member, raw)
                return {
                    "member": name,
                    "member_sha256": hashlib.sha256(raw).hexdigest(),
                    "member_bytes": len(raw),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    "bytes": p.stat().st_size,
                }

            info = emit(name)
            self.assertEqual(read_archive(p, DATE, info)[2]["complete"], 1)
            for field in ("sha256", "member_sha256"):
                self.assertRaises(
                    ValueError, read_archive, p, DATE, {**info, field: "0" * 64}
                )
            self.assertRaises(ValueError, read_archive, p, DATE, emit("../" + name))
