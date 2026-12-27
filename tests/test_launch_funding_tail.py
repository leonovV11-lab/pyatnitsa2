import hashlib
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import numpy as np

import research_launch_funding as funding
import research_launch_funding_tail as tail

START = 1_795_910_400_000
SEAM = 1_795_996_800_000
END = 1_797_811_200_000
BTC = "BTCUSDT"


def row(t, **changes):
    return {
        "symbol": BTC,
        "fundingTime": t,
        "fundingRate": "0.00010000",
        "markPrice": "10.00000000",
        "rateType": "Regular",
        **changes,
    }


def old(symbol=BTC, stamps=(START - 1, START, SEAM - 1)):
    return (
        symbol,
        np.array(stamps, dtype=np.int64),
        np.full(len(stamps), 0.0001),
        np.full(len(stamps), 10.0),
    )


def payload(rows):
    return json.dumps(rows).encode()


class FundingTailTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stderr(StringIO()))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.base = root / "base"
        self.target = root / "tail"
        self.base.mkdir()
        self.load = self.enterContext(
            patch.object(funding, "load_events", side_effect=lambda _: iter([old()]))
        )
        self.enterContext(patch.object(funding, "SNAPSHOT", ("pin", 1, 1, 3)))
        self.conn = self.enterContext(patch.object(tail.http.client, "HTTPSConnection"))
        self.sleep = self.enterContext(patch.object(tail.time, "sleep"))
        self.pages = []
        self.conn.return_value.getresponse.side_effect = self.response

    def response(self):
        status, data = self.pages.pop(0)
        reply = MagicMock()
        reply.__enter__.return_value = reply
        reply.status = status
        reply.read.side_effect = lambda n: data[:n]
        reply.length = 0
        return reply

    def capture(self):
        tail.capture(self.base, self.target)
        manifest = self.target / "verified.json"
        self.enterContext(
            patch.object(tail, "PIN", hashlib.sha256(manifest.read_bytes()).hexdigest())
        )
        return manifest

    def test_exact_calendar_public_endpoint_overlap_and_replay(self):
        self.pages = [
            (
                200,
                payload(
                    [
                        row(START),
                        row(SEAM - 1),
                        row(SEAM),
                        row(SEAM, rateType="Special"),
                        row(END - 1, markPrice="", fundingRate="-0.00001234"),
                    ]
                ),
            )
        ]
        self.capture()
        self.conn.assert_called_once_with("fapi.binance.com", timeout=25)
        method, path = self.conn.return_value.request.call_args.args
        self.assertEqual(method, "GET")
        url = urlsplit(path)
        self.assertEqual(url.path, "/fapi/v1/fundingRate")
        self.assertEqual(
            parse_qs(url.query),
            {
                "symbol": [BTC],
                "startTime": [str(START)],
                "endTime": [str(END - 1)],
                "limit": ["200"],
            },
        )
        self.conn.reset_mock()
        ((symbol, t, r, m),) = tail.extend(iter([old()]), self.target)
        self.assertEqual(symbol, BTC)
        np.testing.assert_array_equal(t, [START - 1, START, SEAM - 1, SEAM, END - 1])
        np.testing.assert_array_equal(r, [0.0001] * 4 + [-0.00001234])
        np.testing.assert_array_equal(m, [10, 10, 10, 10, np.nan])
        self.conn.assert_not_called()
        self.assertEqual(list(self.base.iterdir()), [])

    def test_bad_overlap_aborts_without_sealing_capture(self):
        for i, first in enumerate(
            (
                [],
                [row(START, markPrice="11")],
                [row(START, fundingRate="0.2")],
            )
        ):
            with self.subTest(first=first):
                self.pages = [(200, payload(first + [row(SEAM - 1), row(SEAM)]))]
                destination = self.target / f"try-{i}"
                with self.assertRaises(ValueError):
                    tail.capture(self.base, destination)
                self.assertFalse((destination / "verified.json").exists())

    def test_boundary_special_replayed_current_timestamp_and_regular_advances(self):
        head = [row(START), row(SEAM - 1)] + [row(SEAM + i) for i in range(197)]
        special = row(SEAM + 197, rateType="Special")
        self.pages = [
            (200, payload([*head, special])),
            (200, payload([special, *[row(SEAM + i) for i in range(197, 396)]])),
            (200, payload([])),
        ]
        self.capture()
        requests = self.conn.return_value.request.call_args_list
        self.assertEqual(len(requests), 3)
        self.assertIn(f"startTime={SEAM + 197}", requests[1].args[1])
        self.assertIn(f"startTime={SEAM + 396}", requests[2].args[1])
        self.assertGreaterEqual(self.sleep.call_count, 2)
        ((_, t, _, _),) = tail.extend([old()], self.target)
        self.assertEqual(len(t), 399)
        self.assertTrue(np.all(np.diff(t) > 0))

    def test_full_final_page_does_not_query_past_inclusive_end_time(self):
        rows = [row(START), row(SEAM - 1)]
        rows.extend(row(END - i) for i in range(198, 0, -1))
        self.pages = [(200, payload(rows))]
        self.capture()
        self.conn.return_value.request.assert_called_once()
        ((_, t, _, _),) = tail.extend([old()], self.target)
        self.assertEqual(t[-1], END - 1)

    def test_empty_and_unsupported_do_not_invent_events(self):
        items = [old(BTC, ()), old("ETHUSDT", ())]
        self.load.side_effect = lambda _: iter(items)
        self.pages = [(200, b"[]"), (400, b'{"code":-1121}')]
        with patch.object(funding, "SNAPSHOT", ("pin", 2, 2, 0)):
            self.capture()
            result = list(tail.extend(items, self.target))
        self.assertEqual([len(t) for _, t, _, _ in result], [0, 0])

    def test_no_new_payment_expires_under_original_availability_rules(self):
        self.pages = [(200, payload([row(START), row(SEAM - 1)]))]
        self.capture()
        ((_, t, r, m),) = tail.extend([old()], self.target)
        self.assertEqual(len(t), 3)
        decisions = np.array([SEAM // 1000 + 900, SEAM // 1000 + 900 + 9 * 3600])
        sampled = funding.sample(t, r, m, decisions)
        self.assertEqual(sampled[0, 0], 0.0001)
        self.assertTrue(np.isnan(sampled[1]).all())

    def test_long_gap_crossing_seam_is_measured_between_actual_payments(self):
        before, after = SEAM - 6 * 3600000, SEAM + 6 * 3600000
        self.load.side_effect = lambda _: iter([old(stamps=(START - 1, START, before))])
        self.pages = [(200, payload([row(START), row(before), row(after)]))]
        self.capture()
        result = tail.verify(self.base, self.target)
        self.assertEqual(result["seam_pairs"], 1)
        self.assertEqual(result["seam_gaps_over_9h"], [BTC])

    def test_block_or_redirect_stops_without_retries(self):
        for status in (301, 403, 418, 429, 451):
            self.pages = [(status, b"denied")]
            self.conn.reset_mock()
            with self.assertRaisesRegex(ValueError, str(status)):
                tail.capture(self.base, self.target / str(status))
            self.conn.return_value.request.assert_called_once()

    def test_cli_reuses_cache_and_verifies_offline_even_when_requests_are_exhausted(
        self,
    ):
        self.pages = [(200, payload([row(START), row(SEAM - 1), row(SEAM)]))]
        self.capture()
        self.conn.reset_mock()
        reports = []
        with (
            patch.object(tail, "MAX_CALLS", 1),
            patch.object(Path, "mkdir", side_effect=AssertionError("cache exists")),
        ):
            for action in ("fetch", "verify"):
                with redirect_stdout(StringIO()) as stream:
                    rc = tail.main([action, str(self.base), str(self.target)])
                self.assertEqual(rc, 0, stream.getvalue())
                reports.append(json.loads(stream.getvalue()))
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0]["pages"], 1)
        self.assertEqual(reports[0]["overlap"], 2)
        self.assertEqual(reports[0]["added"], 1)
        self.assertEqual(reports[0]["combined"], 4)
        self.assertEqual(reports[0]["days_missing"], 20)
        self.assertEqual(reports[0]["days_on_partial_symbols"], {BTC: 1})
        self.conn.return_value.request.assert_not_called()

    def test_unsafe_roots_links_wrong_inventory_and_exhausted_budgets(self):
        for target in (self.base, self.base / "raw", self.base.parent):
            with self.assertRaises(ValueError):
                tail.capture(self.base, target)
        with (
            patch.object(Path, "is_junction", return_value=True),
            self.assertRaises(ValueError),
        ):
            tail.capture(self.base, self.target)
        with patch.object(tail, "MAX_CALLS", 0), self.assertRaises(ValueError):
            tail.capture(self.base, self.target)
        with patch.object(tail, "MAX_BYTES", 50), self.assertRaises(ValueError):
            tail.capture(self.base, self.target)
        self.conn.return_value.request.assert_not_called()
        self.pages = [(200, payload([row(START), row(SEAM - 1)]))]
        self.capture()
        with patch.object(tail, "MAX_BYTES", 100), self.assertRaises(ValueError):
            list(tail.extend([old()], self.target))
        extra = self.target / "raw" / "123456789012345678-1795910400000.json"
        extra.write_bytes(b"[]")
        with self.assertRaises(ValueError):
            list(tail.extend([old()], self.target))
        extra.unlink()
        extra.hardlink_to(self.target / "requests.log")
        with self.assertRaises(ValueError):
            list(tail.extend([old()], self.target))

    def test_false_status_or_truncated_response_cannot_enter_cache(self):
        for status, body in (
            (400, b"[]"),
            (400, b'{"code":-9999}'),
            (200, b"[" * 100001),
        ):
            self.pages = [(status, body)]
            with self.assertRaises(ValueError):
                tail.capture(self.base, self.target)
        self.assertFalse(any((self.target / "raw").iterdir()))

    def test_transient_failures_count_against_request_budget_after_restart(self):
        self.conn.return_value.getresponse.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            tail.capture(self.base, self.target)
        self.assertEqual(self.conn.return_value.request.call_count, 3)
        self.assertEqual((self.target / "requests.log").stat().st_size, 3)
        with patch.object(tail, "MAX_CALLS", 3), self.assertRaises(ValueError):
            tail.capture(self.base, self.target)
        self.assertEqual(self.conn.return_value.request.call_count, 3)
        self.assertFalse((self.target / "verified.json").exists())

    def test_throttle_spaces_requests_and_invalid_log_prevents_any_more(self):
        self.pages = [(200, payload([row(START), row(SEAM - 1)])), (200, b"[]")]
        self.load.side_effect = lambda _: iter([old(), old("ETHUSDT", ())])
        with (
            patch.object(funding, "SNAPSHOT", ("pin", 2, 2, 3)),
            patch.object(tail.time, "monotonic", return_value=10.0),
        ):
            self.capture()
        self.sleep.assert_called_once_with(1.0)
        (self.target / "requests.log").write_bytes(b"wrong")
        self.conn.reset_mock()
        with self.assertRaises(ValueError):
            tail.capture(self.base, self.target)
        self.conn.return_value.request.assert_not_called()

    def test_unverified_or_changed_tail_never_reaches_cli_success(self):
        self.pages = [(200, payload([row(START), row(SEAM - 1)]))]
        manifest = self.capture()
        doc = json.loads(manifest.read_bytes())
        doc["query"][1] += 1
        manifest.write_bytes(payload(doc))
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        with patch.object(tail, "PIN", digest), redirect_stdout(StringIO()) as out:
            rc = tail.main(["verify", str(self.base), str(self.target)])
        self.assertEqual(rc, 1)
        self.assertFalse(json.loads(out.getvalue())["ok"])
        with self.assertRaisesRegex(ValueError, "Changed funding manifest"):
            tail.capture(self.base, self.target)

    def test_capture_rejects_empty_and_repeated_source_universe(self):
        self.pages = [(200, payload([row(START), row(SEAM - 1)]))]
        for items in ([], [old(), old()]):
            self.load.side_effect = lambda _, values=items: iter(values)
            with self.assertRaises(ValueError):
                tail.capture(self.base, self.target)
        self.assertFalse((self.target / "verified.json").exists())

    def test_reject_changed_old_count_and_bad_values_outside_overlap(self):
        self.pages = [(200, payload([row(START), row(SEAM - 1)]))]
        self.capture()
        for item in [
            old(stamps=(START, SEAM - 1)),
            old(stamps=(START, START, SEAM - 1)),
        ]:
            with self.assertRaises(ValueError):
                list(tail.extend([item], self.target))
        for column, value in ((0, np.nan), (1, -1.0)):
            item = old()
            item[2:][column][0] = value
            with self.assertRaises(ValueError):
                list(tail.extend([item], self.target))

    def test_tail_sha_is_pinned_independently_of_page_sidecars(self):
        self.pages = [(200, payload([row(START), row(SEAM - 1), row(SEAM)]))]
        self.capture()
        path = next((self.target / "raw").glob("*.json"))
        data = payload([row(START), row(SEAM - 1), row(SEAM, markPrice="11")])
        path.write_bytes(data)
        path.with_suffix(".sha256").write_bytes(
            hashlib.sha256(data).hexdigest().encode()
        )
        with self.assertRaisesRegex(ValueError, "Changed funding history"):
            list(tail.extend([old()], self.target))

    def test_decode_fails_on_duplicates_foreign_rows_and_calendar_errors(self):
        for rows in (
            [row(START - 1)],
            [row(END)],
            [row(START), row(START)],
            [row(SEAM), row(START)],
            [row(START, symbol="ETHUSDT")],
            [row(START, rateType="Future")],
            [row(START, markPrice="NaN")],
            [row(START, fundingRate="1")],
            [row(float(START))],
            [row(START, rateType="Special")] * 200,
            [row(START + i) for i in range(201)],
        ):
            with self.assertRaises(ValueError):
                tail._page(payload(rows), BTC, START)

    def test_modified_archive_manifest_and_old_input_are_rejected_offline(self):
        self.pages = [(200, payload([row(START), row(SEAM - 1), row(SEAM)]))]
        manifest = self.capture()
        self.conn.reset_mock()
        page = next((self.target / "raw").glob("*.json"))
        for path in (page, page.with_suffix(".sha256"), manifest):
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaises(ValueError):
                list(tail.extend([old()], self.target))
            path.write_bytes(data)
        for inputs in ([], [old(), old()], [old("ETHUSDT")], [old(stamps=(SEAM,))]):
            with self.assertRaises(ValueError):
                list(tail.extend(inputs, self.target))
        self.conn.assert_not_called()
