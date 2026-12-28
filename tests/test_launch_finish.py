"""Offline end-to-end week completion with artificial archive objects."""

import hashlib
import json
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qs, unquote, urlparse
from zipfile import ZipFile

import numpy as np

import research_launch_daily as daily
import research_launch_extension as ext
import research_launch_finish as finish
from research_launch_panel import WEEK, mark_data, safe_npz, weekfile


def fixture(symbol, day, slots):
    name = daily._filename(symbol, f"2026-12-{day}")
    first = int(datetime(2026, 12, day, tzinfo=UTC).timestamp()) * 1_000_000
    rows = []
    for k in slots:
        stamp = first + k * 300_000_000
        value = day * 1000 + k
        rows.append(
            f"{stamp},{value},{value},{value},{value},2,{stamp + 299999999},{2 * value},1,1,{value},0\n"
        )
    with BytesIO() as buf:
        with ZipFile(buf, "w") as z:
            z.writestr(name[:-3] + "csv", "".join(rows))
        data = buf.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    return {name: data, name + ".CHECKSUM": f"{digest}  {name}\n".encode()}


class FinishTests(unittest.TestCase):
    def setUp(self):
        self.v = Path(self.enterContext(TemporaryDirectory()))
        self.names = ("BTCUSDT", "NEWUSDT", "OLDUSDT")
        self.old = fixture(self.names[0], 26, [0, 251, 252, 287])
        self.files = fixture(self.names[0], 27, range(288)) | fixture(
            self.names[1], 27, [1, 251, 252]
        )
        self.calls = []
        self.enterContext(
            patch.object(
                daily.spot.PublicFiles,
                "request",
                autospec=True,
                side_effect=self.request,
            )
        )
        self.enterContext(patch.object(daily.launch.time, "sleep"))
        self.enterContext(
            patch.object(daily.shutil, "disk_usage")
        ).return_value.free = 2_000_000_000
        self.enterContext(redirect_stdout(StringIO()))
        old = self.v / "stub10" / "daily"
        path = old / "2026-12-26"
        path.mkdir(parents=True)
        for f, b in self.old.items():
            (path / f).write_bytes(b)
        name = next(iter(self.old))
        self.pins = {name: hashlib.sha256(self.old[name]).hexdigest()}
        self.targets = [
            (
                "BTCUSDT",
                "2026-12-26",
                len(self.old[name]),
                len(self.old[name + ".CHECKSUM"]),
            )
        ]
        self.ids = np.array([0, 2], np.int32)
        self.x = np.full((ext.LENGTH, 2, 9), np.nan)
        self.x[0, 0, 3] = 100
        self.x[WEEK, 1, 3] = 101
        self.x[WEEK + 1, 0, 3] = 102
        index, vals, _ = daily._decode(
            old, self.targets, self.pins, calendar=ext.CALENDAR
        )
        ext.insert(self.x, 0, index, vals)
        safe_npz(
            self.v / "stub10" / "study" / "mark" / weekfile(103),
            week=103,
            ids=self.ids,
            marks=self.x[WEEK : 2 * WEEK, :, 3],
        )
        self.previous = self.enterContext(
            patch.object(
                finish,
                "previous",
                return_value=(
                    self.names,
                    self.targets,
                    self.pins,
                    {"source": {"ok": True}},
                ),
            )
        )
        self.enterContext(
            patch.object(
                ext,
                "matrix",
                side_effect=lambda *_: (self.ids, self.x.copy(), {"ok": True}),
            )
        )

    def request(self, client, path, limit):
        self.assertEqual(client.host, "s3-ap-northeast-1.amazonaws.com")
        self.calls.append(path)
        url = urlparse(path)
        if url.query:
            prefix = parse_qs(url.query)["prefix"][0]
            symbol = prefix.split("/")[4]
            self.assertEqual(
                prefix, daily._prefix(symbol) + daily._filename(symbol, finish.DAY)
            )
            entries = "".join(
                f"<Contents><Key>{daily._prefix(symbol)}{k}</Key><Size>{len(data)}</Size></Contents>"
                for k, data in sorted(self.files.items())
                if k.startswith(symbol + "-")
            )
            return f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{prefix}</Prefix><Marker/><IsTruncated>false</IsTruncated>{entries}</ListBucketResult>".encode()
        name = unquote(url.path).split("/")[-1]
        self.assertIn("2026-12-27", name)
        self.assertEqual(limit, len(self.files[name]))
        return self.files[name]

    def ready(self):
        report = finish.plan(self.v, workers=1)
        self.assertTrue(report["ready"])
        self.assertEqual(len(self.calls), len(self.names))
        self.assertTrue(all("?" in call for call in self.calls))
        finish.collect(self.v, workers=1)
        self.assertEqual(len(self.calls), len(self.names) + 4)
        self.calls.clear()

    def test_unpublished_btc_does_not_freeze_a_plan(self):
        saved = self.files
        self.files = {}
        self.assertFalse(finish.plan(self.v, workers=1)["ready"])
        self.assertEqual(len(self.calls), 1)
        self.assertFalse((self.v / "finish12" / "catalogs.json").exists())
        self.assertEqual(len(list((self.v / "finish12").glob("incomplete-*.json"))), 1)
        self.files = saved
        self.assertTrue(finish.plan(self.v, workers=1)["ready"])

    def test_missing_active_archive_is_reported_separately(self):
        self.targets.append(("OLDUSDT", "2026-12-26", 33, 82))
        status = finish.plan(self.v, workers=1)
        self.assertFalse(status["ready"])
        self.assertEqual(status["missing"], ["OLDUSDT"])
        self.assertFalse((self.v / "finish12" / "catalogs.json").exists())
        report = json.loads((self.v / "finish12" / status["diagnostic"]).read_bytes())
        self.assertEqual(report["missing"], ["OLDUSDT"])
        self.assertEqual(set(report["listings"]), set(self.names))
        self.assertTrue(all("?" in call for call in self.calls))

    def test_unpaired_listing_and_unlisted_objects_rejected(self):
        del self.files["NEWUSDT-5m-2026-12-27.zip.CHECKSUM"]
        with self.assertRaises(ValueError):
            finish.plan(self.v, workers=1)
        self.assertFalse((self.v / "finish12" / "catalogs.json").exists())
        self.files["NEWUSDT-foreign.zip"] = b"x"
        with self.assertRaises(ValueError):
            finish.plan(self.v, workers=1)
        self.assertTrue(all("?" in call for call in self.calls))

    def test_same_six_days_new_asset_and_end_exclusion(self):
        self.ready()
        ids, x = finish.matrix(self.v)
        self.assertEqual(x.shape, (4032, 3, 9))
        np.testing.assert_array_equal(ids, [0, 1, 2])
        cut = WEEK + 1728
        np.testing.assert_array_equal(x[:cut, [0, 2]], self.x[:cut])
        self.assertTrue(np.isnan(x[:cut, 1]).all())
        self.assertTrue(np.isnan(x[cut:, 2]).all())
        self.assertEqual(x[cut - 1, 0, 3], 26251)
        self.assertEqual(x[cut, 0, 3], 26252)
        self.assertEqual(x[cut + 35, 0, 3], 26287)
        self.assertEqual(x[cut + 36, 0, 3], 27000)
        self.assertEqual(x[-1, 0, 3], 27251)
        self.assertEqual(x[-1, 1, 3], 27251)
        self.assertFalse((x[:, :, 3] == 27252).any())
        self.assertFalse((self.v / "finish12" / "study").exists())
        report = finish.build(self.v)
        self.assertEqual(finish.verify(self.v), report)
        self.assertEqual(finish.build(self.v), report)
        self.assertFalse(self.calls)
        saved = mark_data(self.v / "finish12" / "study", 103)
        np.testing.assert_array_equal(saved["marks"], x[WEEK:, :, 3])
        self.assertFalse((self.v / "finish12" / "study" / "panel").exists())

    def test_mismatched_six_day_mark_aborts_without_overwriting(self):
        self.ready()
        self.x[WEEK + 1, 0, 3] = 999
        with self.assertRaises((AssertionError, ValueError)):
            finish.build(self.v)
        self.assertFalse((self.v / "finish12" / "study").exists())

    def test_mismatched_day26_overlap_aborts(self):
        self.ready()
        self.x[WEEK + 1727, 0, 0] = 999
        with self.assertRaises((AssertionError, ValueError)):
            finish.matrix(self.v)
        self.assertFalse(self.calls)

    def test_catalog_and_zip_mutations_break_replay(self):
        self.ready()
        catalog = self.v / "finish12" / "catalogs.json"
        data = catalog.read_bytes()
        doc = json.loads(data)
        doc["unexpected"] = True
        catalog.write_bytes(daily._pack(doc))
        with self.assertRaises(ValueError):
            finish.matrix(self.v)
        catalog.write_bytes(data)
        archive = next((self.v / "finish12" / "daily").rglob("*.zip"))
        archive.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            finish.matrix(self.v)
        self.assertFalse(self.calls)
