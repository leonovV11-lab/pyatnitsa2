import hashlib
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch
from zipfile import ZipFile

import numpy as np

import research_crossspot_data as spot


def archive(symbol="BTCUSDT", rows=None, name=None, month="2024-09"):
    filename = f"{symbol}-1m-{month}.zip"
    if rows is None:
        rows = [candle(0), candle(2)]
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr(name or filename[:-3] + "csv", "\n".join(rows) + "\n")
    body = buf.getvalue()
    checksum = f"{hashlib.sha256(body).hexdigest()}  {filename}\n".encode()
    return filename, body, checksum


def candle(minute, values="1,3,1,2,4", trades="2", taker="2,4"):
    at = 1725148800000 + minute * 60000
    return f"{at},{values},{at + 59999},8,{trades},{taker},0"


def page(names, marker="", more=False):
    prefixes = [spot.PREFIX + name + "/" for name in names]
    entries = "".join(
        f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes
    )
    cursor = f"<NextMarker>{prefixes[-1]}</NextMarker>" if more else ""
    return (
        "<ListBucketResult><Name>data.binance.vision</Name>"
        f"<Prefix>{spot.PREFIX}</Prefix><Marker>{marker}</Marker>{cursor}"
        f"<Delimiter>/</Delimiter><IsTruncated>{str(more).lower()}</IsTruncated>"
        f"{entries}</ListBucketResult>"
    ).encode()


class DataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def store(self, **kwargs):
        name, body, checksum = archive(**kwargs)
        (self.root / name).write_bytes(body)
        (self.root / (name + ".CHECKSUM")).write_bytes(checksum)
        return name

    def seal(self, names=("BTCUSDT",)):
        (self.root / "page-000.xml").write_bytes(page(names))
        symbols, pages = spot.index(self.root, online=False)
        spot._json(self.root / "index.json", {"symbols": symbols, "pages": pages})
        status = {}
        for symbol in names:
            for month in spot.MONTHS:
                name = spot._name(symbol, month)
                status[name] = "available" if (self.root / name).exists() else "absent"
        spot._json(self.root / "download.json", status)
        return status

    def test_unicode_and_exact_minute_grid_without_filling(self):
        self.store(symbol="币安人生USDT")
        self.assertEqual(spot.symbols(self.root), ("币安人生USDT",))
        data = spot.load_asset(self.root, "币安人生USDT")
        self.assertEqual(data.shape, (131040, 9))
        self.assertEqual(data.dtype, np.dtype("float64"))
        np.testing.assert_array_equal(data[0], [1, 3, 1, 2, 4, 8, 2, 2, 4])
        self.assertTrue(np.isnan(data[1]).all())
        self.assertTrue(np.isnan(data[3:]).all())

    def test_checksum_and_filename(self):
        name, body, checksum = archive()
        spot.checked_csv(name, body, checksum)
        for bad in (b"", checksum.replace(b"BTC", b"ETH"), b"0" * 64 + checksum[64:]):
            with self.assertRaises(ValueError):
                spot.checked_csv(name, body, bad)
        with self.assertRaises(ValueError):
            spot.checked_csv(*archive(name="../BTCUSDT-1m-2024-09.csv"))
        with self.assertRaises(ValueError):
            spot.load_asset(self.root, "../BTCUSDT")

    def test_three_month_boundaries(self):
        for month, start, last in zip(
            spot.MONTHS, [0, 43200, 87840], [43199, 87839, 131039]
        ):
            self.store(month=month, rows=[candle(start), candle(last)])
        grid = spot.load_asset(self.root, "BTCUSDT")
        np.testing.assert_array_equal(
            np.flatnonzero(np.isfinite(grid[:, 0])),
            [0, 43199, 43200, 87839, 87840, 131039],
        )

    def test_rejects_bad_timestamps_order_or_shape(self):
        row = candle(0)
        for rows in (
            [candle(-1)],
            [candle(43200)],
            [row, row],
            [candle(1), row],
            [row.replace("1725148800000", "1725148800001")],
            [row.replace("1725148800000", "1725148800000.00001")],
            [row.replace("1725148859999", "1725148860000")],
            [row + ",0"],
            [row[:-2]],
            [row, "", candle(1)],
            [row + "\x00junk"],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.store(rows=rows)
                spot.load_asset(self.root, "BTCUSDT")

    def test_rejects_bad_market_fields(self):
        for pos, value in (
            (1, "0"),
            (1, "NaN"),
            (2, "inf"),
            (2, "1"),
            (3, "2"),
            (4, "5"),
            (5, "-1"),
            (5, "0"),
            (7, "-1"),
            (7, "200"),
            (8, "1.5"),
            (8, "2.00000000000000001"),
            (8, "-1"),
            (8, "0"),
            (9, "5"),
            (9, "-0.1"),
            (10, "0"),
            (10, "7"),
            (10, "9"),
        ):
            with self.subTest(field=pos, value=value), self.assertRaises(ValueError):
                fields = candle(0).split(",")
                fields[pos] = value
                self.store(rows=[",".join(fields)])
                spot.load_asset(self.root, "BTCUSDT")

    def test_orphan_zip_and_orphan_checksum_are_not_gaps(self):
        name, body, checksum = archive()
        for path, data in ((name, body), (name + ".CHECKSUM", checksum)):
            with self.subTest(path=path):
                (self.root / path).write_bytes(data)
                with self.assertRaises(ValueError):
                    spot.load_asset(self.root, "BTCUSDT")
                (self.root / path).unlink()

    def test_offline_report_includes_absent_pairs_and_zero_volume(self):
        zero = "1725148920000,2,2,2,2,0,1725148979999,0,0,0,0,0"
        name = self.store(rows=[candle(0), zero])
        self.seal(("BTCUSDT", "ETHUSDT"))
        with patch.object(
            spot.PublicFiles, "request", side_effect=AssertionError("network")
        ):
            self.assertEqual(spot.symbols(self.root), ("BTCUSDT",))
            report = spot.verify(self.root)
        self.assertTrue(report["ok"])
        self.assertEqual(report["file_counts"], {"available": 1, "absent": 5})
        self.assertEqual(report["rows"], 2)
        self.assertEqual(report["missing_rows"], 2 * spot.MINUTES - 2)
        self.assertEqual(report["gap_rows"], 43200 - 2)
        self.assertEqual(report["zero_volume_rows"], 1)
        self.assertEqual(report["files"][name]["gaps"], [[1, 2], [3, 43200]])
        self.assertEqual(
            report["files"][name]["sha256"],
            hashlib.sha256((self.root / name).read_bytes()).hexdigest(),
        )
        digest = report["files"][name]["sha256"]
        expected = hashlib.sha256(f"{digest}  {name}\n".encode()).hexdigest()
        self.assertEqual(report["manifest_sha256"], expected)
        self.assertEqual(report["coverage"]["observed"][:4], [1, 0, 1, 0])
        self.assertEqual(report["coverage"]["zero_volume"][:4], [0, 0, 1, 0])
        self.assertEqual(report["coverage"]["missing"][:4], [1, 2, 1, 2])
        self.assertEqual(len(report["coverage"]["observed"]), spot.MINUTES)
        self.assertEqual(
            json.loads((self.root / "verification.json").read_bytes()), report
        )

    def test_cli_rejects_incomplete_or_tampered_index(self):
        self.store()
        for file, body in (
            ("index.json", b"{}"),
            ("index.json", b'{"symbols":[],"symbols":[]}'),
            ("page-000.xml", page(["BTCUSDT"], more=True)),
            ("page-000.xml", page(["ETHUSDT"])),
            ("page-001.xml", b"stale"),
            ("download.json", b"{}"),
            ("download.json", b"not json"),
        ):
            with (
                self.subTest(file=file, body=body),
                redirect_stderr(StringIO()),
                redirect_stdout(StringIO()),
            ):
                self.seal()
                (self.root / file).write_bytes(body)
                self.assertNotEqual(spot.main(["verify", str(self.root)]), 0)
                (self.root / file).unlink()

    def test_unverified_months_do_not_count_as_absent_or_verified(self):
        name = self.store()
        status = self.seal()
        status["BTCUSDT-1m-2024-10.zip"] = "missing_manifest"
        spot._json(self.root / "download.json", status)
        (self.root / name).write_bytes(b"broken")
        report = spot.verify(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(
            report["file_counts"], {"invalid": 1, "missing_manifest": 1, "absent": 1}
        )
        self.assertEqual(report["rows"], 0)
        self.assertEqual(report["gap_rows"], 0)

    def test_cli_reports_disagreement_between_files_and_status(self):
        name = self.store()
        status = self.seal()
        status[name] = "absent"
        spot._json(self.root / "download.json", status)
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertNotEqual(spot.main(["verify", str(self.root)]), 0)
        self.assertFalse(
            json.loads((self.root / "verification.json").read_bytes())["ok"]
        )

    def test_cli_validates_pages_and_invalidates_stale_report(self):
        self.store()
        self.seal()
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(spot.main(["verify", str(self.root)]), 0)
            (self.root / "page-000.xml").write_text("<broken>")
            self.assertNotEqual(spot.main(["verify", str(self.root)]), 0)
        self.assertFalse(
            json.loads((self.root / "verification.json").read_bytes())["ok"]
        )

    def test_s3_pagination_and_duplicates(self):
        first = page(["BTCUSDT"], more=True)
        marker = spot.PREFIX + "BTCUSDT/"
        second = page(["ETHUSDT"], marker=marker)
        (self.root / "page-000.xml").write_bytes(first)
        (self.root / "page-001.xml").write_bytes(second)
        self.assertEqual(spot.index(self.root, online=False)[0], ["BTCUSDT", "ETHUSDT"])
        for data in (
            page(["ETHUSDT"]),
            page(["BTCUSDT"], marker=marker),
            page(["ETHUSDT", "ETHUSDT"], marker=marker),
            second.replace(
                b"</IsTruncated>", b"</IsTruncated><IsTruncated>true</IsTruncated>"
            ),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                (self.root / "page-001.xml").write_bytes(data)
                spot.index(self.root, online=False)

    def test_multi_asset_coverage_and_missing_files(self):
        self.store(rows=[candle(0), candle(1)])
        self.store(symbol="ETHUSDT", rows=[candle(1), candle(2)])
        self.seal(("BTCUSDT", "ETHUSDT"))
        report = spot.verify(self.root)
        self.assertEqual(report["coverage"]["observed"][:4], [1, 2, 1, 0])
        self.assertEqual(report["coverage"]["missing"][:4], [1, 0, 1, 2])
        self.assertEqual(report["rows"] + report["missing_rows"], 2 * spot.MINUTES)
        self.assertEqual(report["absent_rows"], 2 * (spot.MINUTES - 43200))
        self.assertEqual(report["unverified_rows"], 0)
        self.assertEqual(report["symbols_available"], 2)
        self.assertEqual(report["symbols_indexed"], 2)

    def test_rejects_unindexed_archives(self):
        self.store()
        self.seal()
        self.store(symbol="DOGEUSDT")
        with self.assertRaises(ValueError):
            spot.symbols(self.root)
        with self.assertRaises(ValueError):
            spot.verify(self.root)

    def test_s3_download_paths_and_absence_are_checked_offline(self):
        job = spot.Download(self.root)
        self.assertEqual(job.client.host, "s3-ap-northeast-1.amazonaws.com")
        name, body, checksum = archive()
        url = f"/data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/{name}"
        with patch.object(job.client, "request", side_effect=[None, None]) as request:
            self.assertEqual(job.one("BTCUSDT", "2024-09"), "absent")
            self.assertEqual(
                request.call_args_list,
                [call(url + ".CHECKSUM", 512), call(url, 0, head=True)],
            )
        with patch.object(job.client, "request", side_effect=[None, b""]):
            self.assertEqual(job.one("BTCUSDT", "2024-09"), "missing_manifest")
        with patch.object(job.client, "request", side_effect=[checksum, None]):
            self.assertEqual(job.one("BTCUSDT", "2024-09"), "missing_zip")
        with patch.object(
            job.client, "request", side_effect=[checksum, body]
        ) as request:
            self.assertEqual(job.one("BTCUSDT", "2024-09"), "available")
            self.assertEqual(
                request.call_args_list,
                [call(url + ".CHECKSUM", 512), call(url, spot.MAX_ZIP)],
            )
            self.assertEqual((self.root / name).read_bytes(), body)
            self.assertEqual((self.root / (name + ".CHECKSUM")).read_bytes(), checksum)
        with patch.object(job.client, "request", side_effect=AssertionError("network")):
            self.assertEqual(job.one("BTCUSDT", "2024-09"), "available")

    def test_numeric_boundary_and_table_endings(self):
        # Round-off below one USDT quote unit on a one-price candle.
        row = "1725148800000,2,2,2,2,4,1725148859999,7.99999999,2,2,4,0"
        for ending in ("", "\n", "\r\n"):
            minutes, data = spot._parse((row + ending).encode(), 0, 43200)
            self.assertEqual(minutes.tolist(), [0])
            self.assertEqual(data[0, 5], 7.99999999)
