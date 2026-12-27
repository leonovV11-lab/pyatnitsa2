import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, unquote, urlparse
from zipfile import ZipFile

import numpy as np

import research_launch_daily as daily


def candle(day, slot=0, ending=-1):
    start = (
        int(datetime(2026, 12, day, tzinfo=UTC).timestamp()) + 300 * slot
    ) * 1_000_000
    return f"{start},1,3,1,2,4,{start + 300_000_000 + ending},8,2,2,4,0"


def files(symbol, day, rows=None, member=None):
    name = f"{symbol}-5m-2026-12-{day:02}.zip"
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        z.writestr(member or name[:-3] + "csv", "\n".join(rows or [candle(day)]) + "\n")
    data = buffer.getvalue()
    return {
        name: data,
        name + ".CHECKSUM": f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode(),
    }


class DailyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(daily.launch.time, "sleep"))
        self.enterContext(
            patch.object(daily.shutil, "disk_usage")
        ).return_value.free = 2_000_000_000
        self.enterContext(
            patch.object(
                daily.spot.PublicFiles,
                "request",
                autospec=True,
                side_effect=self.request,
            )
        )
        self.calls = []
        self.names = ("ETHUSDT", "OLDUSDT", "BTCUSDT")
        self.objects = {
            "BTCUSDT": files("BTCUSDT", 1, [candle(1, 0), candle(1, 3)])
            | files("BTCUSDT", 22),
            "ETHUSDT": files("ETHUSDT", 21, [candle(21, 287)]),
            "NEWUSDT": files("NEWUSDT", 1),
        }

    def request(self, client, path, limit):
        self.assertEqual(client.host, "s3-ap-northeast-1.amazonaws.com")
        self.assertTrue(path.startswith("/data.binance.vision"))
        self.calls.append(path)
        query = parse_qs(urlparse(path).query)
        if query:
            prefix = query["prefix"][0]
            if "delimiter" in query:
                self.assertEqual(prefix, "data/spot/daily/klines/")
                self.assertEqual(query["delimiter"], ["/"])
                entries = "".join(
                    f"<CommonPrefixes><Prefix>{prefix}{symbol}/</Prefix></CommonPrefixes>"
                    for symbol in sorted([*self.objects, "ETHBTC"])
                )
                labels = "<Delimiter>/</Delimiter><Marker/>"
            else:
                symbol = prefix.split("/")[4]
                self.assertEqual(prefix, f"data/spot/daily/klines/{symbol}/5m/")
                marker = prefix + symbol + "-5m-2026-12-"
                self.assertEqual(query["marker"], [marker])
                labels = f"<Marker>{marker}</Marker>"
                entries = "".join(
                    f"<Contents><Key>{prefix}{name}</Key><Size>{len(data)}</Size></Contents>"
                    for name, data in sorted(self.objects.get(symbol, {}).items())
                )
            data = (
                f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{prefix}</Prefix>{labels}<IsTruncated>false</IsTruncated><MaxKeys>1000</MaxKeys>{entries}</ListBucketResult>"
            ).encode()
        else:
            name = unquote(path.split("/")[-1])
            symbol = name.split("-")[0]
            self.assertEqual(
                unquote(path),
                f"/data.binance.vision/data/spot/daily/klines/{symbol}/5m/{name}",
            )
            data = self.objects[symbol][name]
        self.assertLessEqual(len(data), limit)
        return data

    def fetch(self):
        return daily.fetch(self.root, self.names, workers=1)

    def test_public_inventory_order_bounds_checksum_and_replay(self):
        self.fetch()
        self.assertEqual(len(self.calls), 1 + 4 + 4)
        report = json.loads((self.root / "download.json").read_bytes())
        self.assertEqual(len(report["files"]), 2)
        self.assertEqual(report["daily_only"], ["NEWUSDT"])
        self.assertEqual(report["fixed_only"], ["OLDUSDT"])
        self.calls.clear()
        self.fetch()
        self.assertFalse(self.calls)

    def test_no_partial_or_foreign_catalog(self):
        for key in ("BTCUSDT-5m-2026-12-01.zip", "BTCUSDT-5m-2026-12-01.zip.CHECKSUM"):
            self.objects["BTCUSDT"] = files("BTCUSDT", 1)
            del self.objects["BTCUSDT"][key]
            with self.assertRaises(ValueError):
                self.fetch()
        self.objects["BTCUSDT"] = files("ETHUSDT", 1)
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(any(".zip" in path for path in self.calls))

    def test_reject_wrong_member_or_hash(self):
        self.objects["BTCUSDT"] = files("BTCUSDT", 1, member="../foo.csv")
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(list(self.root.rglob("*.zip")))

    def test_tampering_after_download_fails(self):
        self.fetch()
        next(self.root.rglob("*.zip")).write_bytes(b"tampered")
        self.calls.clear()
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.calls)

    def test_limit_unsafe_names_workers_and_stop(self):
        with self.assertRaises(ValueError):
            daily.fetch(self.root, ("../BTCUSDT",))
        with self.assertRaises(ValueError):
            daily.fetch(self.root, self.names, workers=9)
        with (
            patch.object(daily, "RESERVE", 3_000_000_000),
            self.assertRaises(daily.spot.AccessStopped),
        ):
            self.fetch()
        self.assertFalse(self.calls)
        with patch.object(
            daily.spot.PublicFiles,
            "request",
            side_effect=daily.spot.AccessStopped("HTTP 429"),
        ) as request:
            with self.assertRaises(daily.spot.AccessStopped):
                self.fetch()
            request.assert_called_once()

    def test_sparse_daily_calendar_names_order_and_offline_integrity(self):
        self.fetch()
        self.calls.clear()
        report = daily.verify(self.root, self.names)
        self.assertEqual(report["archives"], 2)
        self.assertEqual(report["symbols_available"], 2)
        self.assertEqual(report["absent"], ["OLDUSDT"])
        self.assertEqual(report["rows"], 3)
        self.assertEqual(report["missing_rows"], 3 * 6048 - 3)
        self.assertEqual(report["absent_rows"], 6048)
        self.assertEqual(report["days"]["2026-12-01"]["rows"], 2)
        self.assertEqual(report["days"]["2026-12-02"]["archives"], 0)
        self.assertEqual(report["files"]["BTCUSDT"]["gaps"], [[1, 3], [4, 6048]])
        self.assertEqual(report["coverage"]["observed"][:5], [1, 0, 0, 1, 0])
        self.assertEqual(
            report, json.loads((self.root / "verification.json").read_bytes())
        )
        self.assertEqual(report, daily.verify(self.root, tuple(reversed(self.names))))
        names, data = daily.december(self.root, self.names)
        self.assertEqual(names, ("ETHUSDT", "BTCUSDT"))
        self.assertEqual(data.shape, (6048, 2, 9))
        self.assertEqual(data.dtype, np.float64)
        np.testing.assert_equal(data[0, 1], [1, 3, 1, 2, 4, 8, 2, 2, 4])
        np.testing.assert_equal(data[-1, 0], data[0, 1])
        self.assertTrue(np.isnan(data[1]).all())
        self.assertEqual(int(np.isfinite(data).sum()), 27)
        self.assertFalse(self.calls)

    def test_december_clock_rejects_wrong_day_unsorted_or_duplicate_rows(self):
        for rows in (
            [candle(2)],
            [candle(1), candle(2)],
            [candle(1, 2), candle(1)],
            [candle(1), candle(1)],
            [candle(1, 0, -2)],
            [candle(1).replace(",8,2,2,4,0", ",8,2,9,4,0")],
        ):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as dest:
                self.objects["BTCUSDT"] = files("BTCUSDT", 1, rows)
                folder = Path(dest)
                daily.fetch(folder, self.names, workers=1)
                self.calls.clear()
                with self.assertRaises(ValueError):
                    daily.verify(folder, self.names)
                self.assertFalse((folder / "verification.json").exists())
                self.assertFalse(self.calls)

    def test_precision_exception_requires_actual_gap_across_midnight(self):
        self.objects["BTCUSDT"] = files("BTCUSDT", 1, [candle(1, 287, -1000)]) | files(
            "BTCUSDT", 2
        )
        self.fetch()
        with self.assertRaises(ValueError):
            daily.verify(self.root, self.names)
        self.objects["BTCUSDT"] = files("BTCUSDT", 1, [candle(1, 287, -1000)]) | files(
            "BTCUSDT", 2, [candle(2, 1)]
        )
        with tempfile.TemporaryDirectory() as dest:
            daily.fetch(Path(dest), self.names, workers=1)
            report = daily.verify(Path(dest), self.names)
            self.assertEqual(report["files"]["BTCUSDT"]["terminal_ms_close"], [287])

    def test_supplement_uses_only_pinned_extra_listing_and_own_files(self):
        with self.assertRaises(ValueError):
            daily.fetch_supplement(self.root, self.names, workers=1)
        self.assertFalse(self.calls)
        self.fetch()
        daily.verify(self.root, self.names)
        old = {p: p.read_bytes() for p in self.root.glob("*.json")}
        self.calls.clear()
        daily.fetch_supplement(self.root, self.names, workers=1)
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all("NEWUSDT-5m-2026-12-01.zip" in url for url in self.calls))
        self.calls.clear()
        extra = daily.verify(self.root, self.names, extra=True)
        self.assertEqual(extra["archives"], 1)
        self.assertEqual(extra["symbols"], ["NEWUSDT"])
        self.assertTrue((self.root / "supplement" / "verification.json").is_file())
        labels, data = daily.supplement(self.root)
        self.assertEqual(labels, ("NEWUSDT",))
        self.assertEqual(data.shape, (6048, 1, 9))
        self.assertEqual(int(np.isfinite(data).sum()), 9)
        self.assertEqual(old, {p: p.read_bytes() for p in self.root.glob("*.json")})
        daily.fetch_supplement(self.root, self.names, workers=1)
        self.assertFalse(self.calls)
        next((self.root / "supplement").rglob("*.zip")).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            daily.supplement(self.root)
        self.assertNotIn("NEWUSDT", daily.december(self.root, self.names)[0])
        self.assertFalse(self.calls)

    def test_changed_zip_and_checksum_rejected_even_if_rehashed(self):
        self.fetch()
        daily.verify(self.root, self.names)
        self.calls.clear()
        for name, data in files("ETHUSDT", 21, [candle(21, 286)]).items():
            (self.root / "2026-12-21" / name).write_bytes(data)
        with self.assertRaises(ValueError):
            daily.december(self.root, self.names)
        self.assertFalse(self.calls)

    def test_truncated_or_changed_local_capture_never_returns_a_partial_panel(self):
        self.fetch()
        daily.verify(self.root, self.names)
        self.calls.clear()
        for name in [
            "download.json",
            "catalogs.json",
            "verification.json",
            "catalogs/BTCUSDT.xml",
            "page-000.xml",
        ]:
            path = self.root / name
            data = path.read_bytes()
            path.write_bytes(data[:-1])
            with (
                self.subTest(name=name),
                self.assertRaises((ValueError, daily.XML.ParseError)),
            ):
                daily.december(self.root, self.names)
            path.write_bytes(data)
        with self.assertRaises(ValueError):
            daily.december(self.root, ("NEWUSDT", "BTCUSDT"))
        (self.root / "2026-12-02" / "extra.zip").write_bytes(b"extra")
        with self.assertRaises(ValueError):
            daily.december(self.root, self.names)
        self.assertFalse(self.calls)

    def test_no_incomplete_or_malformed_s3_page_or_marker(self):
        prefix = daily.PREFIX
        key = prefix + "BTCUSDT/"
        contents = f"<CommonPrefixes><Prefix>{key}</Prefix></CommonPrefixes>"
        page = f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{prefix}</Prefix><Delimiter>/</Delimiter><Marker/><MaxKeys>1</MaxKeys><IsTruncated>true</IsTruncated><NextMarker>{key}</NextMarker>{contents}</ListBucketResult>"
        self.assertEqual(daily._page(page.encode(), ""), (["BTCUSDT"], key))
        for changed in (
            page.replace("data.binance.vision", "foreign"),
            page.replace("BTCUSDT/", "../"),
            page.replace("true", "false"),
            page.replace("MaxKeys>1", "MaxKeys>2"),
            page.replace("<Marker/>", "<Marker/><Marker/>"),
            page.replace(
                "<Marker/>", "<Marker/><Contents><Key>foreign</Key></Contents>"
            ),
        ):
            with self.assertRaises(ValueError):
                daily._page(changed.encode(), "")
        with self.assertRaises(ValueError):
            daily._page(page.encode(), key)

    def test_global_budget_and_checksum_before_zip(self):
        with (
            patch.object(daily, "MAX_BYTES", 10),
            self.assertRaises(daily.spot.AccessStopped),
        ):
            self.fetch()
        self.assertFalse(list(self.root.rglob("*.xml")))
        self.calls.clear()
        key = "BTCUSDT-5m-2026-12-01.zip.CHECKSUM"
        self.objects["BTCUSDT"][key] = self.objects["BTCUSDT"][key].replace(
            b"BTCUSDT", b"ETHUSDT"
        )
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(any(url.endswith(".zip") for url in self.calls))
        self.assertFalse((self.root / "download.json").exists())

    def test_zero_volumes_are_observations_and_excess_rows_fail(self):
        idle = (
            candle(1)
            .replace(",1,3,1,2,4,", ",2,2,2,2,0,")
            .replace(",8,2,2,4,0", ",0,0,0,0,0")
        )
        self.objects["BTCUSDT"] = files(
            "BTCUSDT", 1, [idle] + [candle(1, i) for i in range(1, 288)]
        )
        self.fetch()
        report = daily.verify(self.root, self.names)
        self.assertEqual(report["days"]["2026-12-01"]["gap_rows"], 0)
        self.assertEqual(report["zero_volume_rows"], 1)
        names, data = daily.december(self.root, self.names)
        self.assertEqual(data[0, names.index("BTCUSDT"), 4], 0.0)
        self.assertEqual(report["coverage"]["zero_volume"][0], 1)
        self.objects["BTCUSDT"] = files("BTCUSDT", 1, [candle(1)] * 289)
        with tempfile.TemporaryDirectory() as dest:
            daily.fetch(Path(dest), self.names, workers=1)
            with self.assertRaises(ValueError):
                daily.verify(Path(dest), self.names)

    def test_resume_fetches_only_missing_side_and_uses_pins(self):
        self.fetch()
        path = self.root / "2026-12-21" / "ETHUSDT-5m-2026-12-21.zip"
        path.unlink()
        self.calls.clear()
        self.fetch()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0].endswith(path.name))
        path.with_suffix(".zip.CHECKSUM").unlink()
        self.calls.clear()
        self.fetch()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0].endswith(path.name + ".CHECKSUM"))
        self.calls.clear()
        path.unlink()
        with self.assertRaises(ValueError):
            daily.verify(self.root, self.names)
        self.assertFalse(self.calls)

    def test_cli_verify_offline_then_isolated_extra(self):
        with (
            tempfile.TemporaryDirectory() as source,
            patch.object(daily, "_fixed", return_value=self.names),
        ):
            args = [source, str(self.root), "--workers", "1"]
            self.assertEqual(daily.main(["fetch", *args]), 0)
            self.calls.clear()
            self.assertEqual(daily.main(["verify", *args]), 0)
            self.assertFalse(self.calls)
            self.assertEqual(daily.main(["fetch-extra", *args]), 0)
            self.assertEqual(len(self.calls), 2)
            self.calls.clear()
            self.assertEqual(daily.main(["verify-extra", *args]), 0)
            self.assertFalse(self.calls)

    def test_changed_index_or_catalog_bytes_never_trigger_new_requests(self):
        self.fetch()
        self.calls.clear()
        for path in (
            self.root / "page-000.xml",
            self.root / "catalogs" / "BTCUSDT.xml",
        ):
            old = path.read_bytes()
            path.write_bytes(old + b"\n")
            with self.assertRaises(ValueError):
                daily.verify(self.root, self.names)
            path.write_bytes(old)
        self.assertFalse(self.calls)

    def test_changed_pin_rejected_before_retrieving_missing_zip(self):
        self.fetch()
        self.calls.clear()
        path = self.root / "download.json"
        doc = json.loads(path.read_bytes())
        doc["files"]["ETHUSDT-5m-2026-12-21.zip"] = "f" * 64
        path.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":")))
        (self.root / "2026-12-21" / "ETHUSDT-5m-2026-12-21.zip").unlink()
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.calls)

    def test_space_checked_for_all_missing_files_before_first_zip_request(self):
        self.fetch()
        self.calls.clear()
        files = list(self.root.rglob("*.zip"))
        size = daily._size(self.root)
        for path in files:
            path.unlink()
        with (
            patch.object(daily, "MAX_BYTES", size - 1),
            self.assertRaises(daily.spot.AccessStopped),
        ):
            self.fetch()
        self.assertFalse(self.calls)
        with patch.object(daily, "MAX_BYTES", size):
            self.fetch()
        self.assertEqual(len(self.calls), len(files))

    def test_reject_oversized_daily_member_before_decompression(self):
        with (
            patch.object(daily, "MAX_CSV", 10),
            patch.object(
                ZipFile, "read", side_effect=AssertionError("read oversized CSV")
            ),
            self.assertRaises(ValueError),
        ):
            self.fetch()
        self.assertFalse(list(self.root.rglob("*.zip")))

    def test_verify_sha_before_parsing_untrusted_zip(self):
        key = "BTCUSDT-5m-2026-12-01.zip"
        self.objects["BTCUSDT"][key] = b"x" * len(self.objects["BTCUSDT"][key])
        with (
            patch.object(
                daily, "ZipFile", side_effect=AssertionError("read corrupted ZIP")
            ),
            self.assertRaises(ValueError),
        ):
            self.fetch()
        self.assertFalse(list(self.root.rglob("*.zip")))
