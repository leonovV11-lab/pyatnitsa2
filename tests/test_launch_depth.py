import hashlib
import http.client
import tempfile
import unittest
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import research_launch_depth as depth

DAY = "2025-01-01"
HEAD = "timestamp,percentage,depth,notional"


def pair(clock, bid: int | str = 100, ask=101, day=DAY):
    return [f"{day} {clock},-1.00,1.00000000,{bid}", f"{day} {clock},1,1,{ask}"]


def csv(*rows):
    return ("\n".join([HEAD, *rows]) + "\n").encode()


def archive(day, raw, member=None):
    name = depth._name(day)
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr(member or name[:-3] + "csv", raw)
    body = buf.getvalue()
    return body, f"{hashlib.sha256(body).hexdigest()}  {name}\n".encode()


class Reduction(unittest.TestCase):
    def run_day(self, *rows):
        return depth._reduce(DAY, csv(*rows), depth.EMPTY)

    def test_exact_pair_last_valid_and_five_minute_boundary(self):
        chosen, stats, _ = self.run_day(
            *pair("00:05:00", 101, 102),
            *pair("00:00:00"),
            *pair("00:04:59", 100, 103),
            *pair("00:04:57", 100, 101),
            *pair("00:04:58", 101, 100),
        )
        self.assertEqual([r[0] - depth._epoch(DAY) for r in chosen], [297, 300])
        self.assertEqual(chosen[0][1:], [100 * depth.UNIT, 101 * depth.UNIT])
        self.assertEqual(stats["too_wide"], 1)
        self.assertEqual(stats["crossed"], 1)

    def test_duplicate_or_single_side_is_never_paired(self):
        bad = pair("00:01:00")
        chosen, stats, _ = self.run_day(
            *bad,
            bad[0],
            pair("00:02:00")[0],
            pair("00:02:01")[1],
            *pair("00:03:00", 0, 1),
            *pair("00:03:30", "NaN", 1),
        )
        self.assertFalse(chosen)
        self.assertEqual(stats["duplicate_bid"], 1)
        self.assertEqual(stats["missing_bid"], 1)
        self.assertEqual(stats["missing_ask"], 1)
        self.assertEqual(stats["invalid_bid"], 2)

    def test_third_unchanged_side_excluded_without_revising_past(self):
        raw = [*pair("00:01:00"), *pair("00:06:00", 99, 101)]
        before, _, state = self.run_day(*raw)
        after, stats, _ = self.run_day(
            *raw, *pair("00:11:00"), *pair("00:16:00", 99, 101)
        )
        self.assertEqual(before, after)
        self.assertEqual(len(after), 2)
        self.assertEqual(stats["frozen_ask"], 2)
        d = "2025-01-02"
        tail, counts, _ = depth._reduce(
            d, csv(*pair("00:00:00", day=d), *pair("00:05:00", 101, 102, d)), state
        )
        self.assertEqual(counts["frozen_ask"], 1)
        self.assertEqual(len(tail), 1)

    def test_inclusive_width_and_wrong_dates(self):
        chosen, _, _ = self.run_day(*pair("00:00:01", 99, 101))
        self.assertEqual(len(chosen), 1)
        with self.assertRaises(ValueError):
            self.run_day(*pair("00:00:01", day="2025-02-01"))
        with self.assertRaises(ValueError):
            depth._reduce(DAY, b"foreign", depth.EMPTY)

    def test_bounded_member_and_sha(self):
        body, check = archive(DAY, csv(*pair("00:00:01")))
        self.assertEqual(depth._csv(DAY, body, check), csv(*pair("00:00:01")))
        with self.assertRaises(ValueError):
            depth._csv(DAY, body[:-1], check)
        with self.assertRaises(ValueError):
            depth._csv(DAY, *archive(DAY, b"bad", "../bad.csv"))
        with patch.object(depth, "MAX_CSV", 5), self.assertRaises(ValueError):
            depth._csv(DAY, body, check)


class Grid(unittest.TestCase):
    def test_exact_boundaries_and_separate_periods(self):
        base = int(datetime(2024, 12, 29, 21, tzinfo=UTC).timestamp())
        self.assertEqual(depth._bin(base - 4500), (0, 0))
        self.assertIsNone(depth._bin(base - 4501))
        self.assertEqual(depth._bin(base - 4200), (0, 1))
        self.assertEqual(depth._bin(base - 901), (0, 11))
        self.assertIsNone(depth._bin(base - 900))
        self.assertEqual(depth._days(False)[0], "2024-12-29")
        self.assertEqual(depth._days(False)[-1], "2026-12-26")
        self.assertEqual(depth._days(True)[0], "2024-06-09")
        self.assertEqual(depth._days(True)[-1], "2024-08-25")
        e = int(datetime(2024, 6, 9, 21, tzinfo=UTC).timestamp())
        self.assertEqual(depth._bin(e - 4500, True), (-29 * 42, 0))
        self.assertIsNone(depth._bin(e - 4500))

    def test_median_of_ratios_and_threshold_across_utc_midnight(self):
        base = int(datetime(2024, 12, 30, 1, tzinfo=UTC).timestamp())
        rows = [
            [base - 4500 + j * 300, (1 + j) * depth.UNIT, (20 + j * j) * depth.UNIT]
            for j in range(10)
        ]
        x = depth._matrix(rows, False)
        self.assertEqual(x.shape, (4362, 3))
        self.assertEqual(x[1, 2], 10)
        self.assertEqual(x[0, 2], 0)
        expected = np.median(
            [(1 + j - 20 - j * j) / (1 + j + 20 + j * j) for j in range(10)]
        )
        self.assertAlmostEqual(x[1, 0], expected)
        self.assertEqual(x[1, 1], np.median([21 + j + j * j for j in range(10)]))
        y = depth._matrix(rows[:-1], False)
        self.assertTrue(np.isnan(y[1, :2]).all())
        self.assertEqual(y[1, 2], 9)
        for bad in (rows + [rows[-1]], rows + [[base - 900, 1, 1]]):
            with self.assertRaises(ValueError):
                depth._matrix(bad, False)


class Capture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(depth.time, "sleep"))
        self.free = self.enterContext(patch.object(depth.shutil, "disk_usage"))
        self.free.return_value.free = 2_000_000_000

    def test_retries_transport_only_and_stops_on_denial(self):
        job = depth._Job(self.root)
        with patch.object(
            depth._Wire,
            "request",
            side_effect=[http.client.RemoteDisconnected("closed"), b"ok"],
        ) as request:
            self.assertEqual(job.request("/test", 2), b"ok")
            self.assertEqual(request.call_count, 2)
        with (
            patch.object(
                depth._Wire, "request", side_effect=depth.spot.AccessStopped("HTTP 429")
            ) as request,
            self.assertRaises(depth.spot.AccessStopped),
        ):
            job.request("/test", 2)
        request.assert_called_once()

    def test_reserved_bytes_persist_and_disk_limits(self):
        job = depth._Job(self.root)
        job.reserve("/test", 1000)
        job.received(32)
        again = depth._Job(self.root)
        self.assertEqual(again.payload, 32)
        self.assertGreaterEqual(again.charged, 1000)
        with (
            patch.object(depth, "TRAFFIC", 1000),
            self.assertRaises(depth.spot.AccessStopped),
        ):
            again.reserve("/test", 1000)
        with self.assertRaises(depth.spot.AccessStopped):
            job.check(20_000_001)
        self.free.return_value.free = 949_999_999
        with self.assertRaises(depth.spot.AccessStopped):
            job.check()

    def test_offline_checkpoint_replay_and_missing_day(self):
        day = "2024-12-29"
        rows = []
        for i in range(12):
            minute = 19 * 60 + 45 + i * 5
            rows.extend(
                pair(f"{minute // 60:02}:{minute % 60:02}:01", 100 + i, 101 + i, day)
            )
        body, check = archive(day, csv(*rows))
        prefix = depth.PREFIX + day[:7] + "-"
        key = depth.PREFIX + day + ".zip"
        page = f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{prefix}</Prefix><Marker/><IsTruncated>false</IsTruncated><Contents><Key>{key}</Key><Size>{len(body)}</Size></Contents><Contents><Key>{key}.CHECKSUM</Key><Size>{len(check)}</Size></Contents></ListBucketResult>".encode()
        with (
            patch.object(depth, "_days", return_value=(day, "2024-12-30")),
            patch.object(
                depth._Wire, "request", side_effect=[page, check, body]
            ) as request,
        ):
            depth.fetch(self.root, workers=1)
            depth.fetch(self.root, workers=1)
            self.assertEqual(request.call_count, 3)
            self.assertFalse(list(self.root.rglob("*.zip")))
            report = depth.verify(self.root)
            self.assertEqual(report["absent_days"], ["2024-12-30"])
            self.assertEqual(report, depth.verify(self.root))
            x = depth.load(self.root, 0)
            self.assertEqual(x.shape, (42, 3))
            self.assertEqual(x[0, 2], 12)
            self.assertEqual(x[0, 1], 212)
            self.assertTrue(np.isnan(x[1:, :2]).all())
            self.assertEqual(depth.load(self.root, 103).shape, (36, 3))
            self.assertEqual(request.call_count, 3)
            path = self.root / "days" / (day + ".z")
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                depth.verify(self.root)

    def test_reject_outside_weeks(self):
        for w in (-30, -18, -1, 104):
            with self.assertRaises(ValueError):
                depth.load(self.root, w)
        with self.assertRaises(TypeError):
            depth.load(self.root, True)
