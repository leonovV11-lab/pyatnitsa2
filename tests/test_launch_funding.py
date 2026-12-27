import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import research_launch_funding as funding

START = 1_567_296_000_000
END = 1_795_996_800_000
HOUR = 3_600_000
SYMBOL = "BTCUSDT"
QUERY = ["https://fapi.binance.com/fapi/v1/fundingRate", START, END, 1000]


def event(stamp, **changes):
    return {
        "symbol": SYMBOL,
        "fundingTime": stamp,
        "fundingRate": "-0.00012000",
        "markPrice": "12.50000000",
        "rateType": "Regular",
        **changes,
    }


class FundingArchiveTests(unittest.TestCase):
    def archive(self, symbols):
        root = Path(self.enterContext(TemporaryDirectory()))
        raw = root / "raw"
        raw.mkdir()
        (raw / "request.json").write_bytes(json.dumps(QUERY).encode())
        index = {}
        for symbol, (pages, count, status) in symbols.items():
            prefix = hashlib.sha256(symbol.encode()).hexdigest()[:18]
            hashes = {}
            for cursor, rows in pages.items():
                path = raw / f"{prefix}-{cursor}.json"
                data = rows if isinstance(rows, bytes) else json.dumps(rows).encode()
                path.write_bytes(data)
                hashes[path.name] = hashlib.sha256(data).hexdigest()
                path.with_suffix(".sha256").write_bytes(hashes[path.name].encode())
            index[symbol] = {"status": status, "count": count, "hashes": hashes}
        data = json.dumps(index, ensure_ascii=False).encode()
        (root / "verified.json").write_bytes(data)
        self.enterContext(
            patch.object(
                funding,
                "SNAPSHOT",
                (
                    hashlib.sha256(data).hexdigest(),
                    len(index),
                    sum(len(d["hashes"]) for d in index.values()),
                    sum(d["count"] for d in index.values()),
                ),
            )
        )
        return root

    def single(self, rows, count=1, status="complete"):
        return self.archive({SYMBOL: ({START: rows}, count, status)})

    def test_regular_only_with_missing_marks_and_empty_symbols(self):
        rows = [
            event(START, rateType="Special"),
            event(START),
            event(START + 1, markPrice=""),
            event(START + 2, markPrice="0.00000000"),
            event(START + 3, markPrice=None, fundingRate="0"),
            event(START + 4, rateType="Special"),
        ]
        root = self.archive(
            {
                SYMBOL: ({START: rows}, 4, "complete"),
                "币安人生USDT": ({START: []}, 0, "empty"),
                "ZZZUSDT": ({START: {"code": -1121}}, 0, "unsupported"),
            }
        )
        stream = funding.load_events(root)
        self.assertIs(iter(stream), stream)
        symbol, times, rates, marks = next(stream)
        self.assertEqual(symbol, SYMBOL)
        self.assertEqual(times.dtype, np.int64)
        self.assertEqual(rates.dtype, np.float64)
        self.assertEqual(marks.dtype, np.float64)
        np.testing.assert_array_equal(times, START + np.arange(4))
        np.testing.assert_array_equal(rates, [-0.00012] * 3 + [0.0])
        np.testing.assert_array_equal(marks, [12.5, np.nan, np.nan, np.nan])
        remaining = {s: (len(t), len(r), len(m)) for s, t, r, m in stream}
        self.assertEqual(remaining, {"币安人生USDT": (0, 0, 0), "ZZZUSDT": (0, 0, 0)})

    def test_full_page_with_trailing_special_replays_its_time_only_once(self):
        edge = START + 999
        first = [event(START + i) for i in range(999)]
        special = event(edge, rateType="Special")
        pages = {
            START: [*first, special],
            edge: [special, event(edge), event(edge + 1)],
        }
        root = self.archive({SYMBOL: (pages, 1001, "complete")})
        ((_, times, _, _),) = funding.load_events(root)
        np.testing.assert_array_equal(times, START + np.arange(1001))
        pages = {START: [*first, special], edge + 1: [event(edge + 1)]}
        with self.assertRaises(ValueError):
            list(funding.load_events(self.archive({SYMBOL: (pages, 1000, "complete")})))

    def test_full_regular_page_requires_successor_and_never_skips_a_cursor(self):
        full = [event(START + i) for i in range(1000)]
        pages = {START: full, START + 1000: []}
        root = self.archive({SYMBOL: (pages, 1000, "complete")})
        self.assertEqual(len(next(funding.load_events(root))[1]), 1000)
        for pages in (
            {START: full},
            {START: full, START + 1001: []},
            {START: full, START + 1000: [event(START + 999)]},
            {START: full, START + 1000: [], START + 1001: []},
            {START: [event(START, rateType="Special")] * 1000},
        ):
            root = self.archive({SYMBOL: (pages, 1000, "complete")})
            with self.assertRaises(ValueError):
                list(funding.load_events(root))

    def test_bad_identity_types_numbers_order_and_summary_are_rejected(self):
        for rows in (
            [event(START, symbol="ETHUSDT")],
            [event(START - 1)],
            [event(END)],
            [event(float(START))],
            [event(START, rateType="Unknown")],
            [event(START, fundingRate=True)],
            [event(START, fundingRate="Infinity")],
            [event(START, fundingRate="-1")],
            [event(START, fundingRate="1e-4")],
            [event(START, markPrice="NaN")],
            [event(START, markPrice="-1")],
            [event(START), event(START)],
            [event(START + 1), event(START, rateType="Special")],
            [event(START)] * 1001,
            b'[{"symbol":"BTCUSDT","symbol":"BTCUSDT"}]',
            {"code": -9999},
            [],
        ):
            with self.subTest(case=str(rows)[:140]), self.assertRaises(ValueError):
                list(funding.load_events(self.single(rows)))
        for count, status in (
            (0, "complete"),
            (2, "complete"),
            (1001, "complete"),
            (1, "empty"),
        ):
            with self.assertRaises(ValueError):
                list(funding.load_events(self.single([event(START)], count, status)))

    def test_manifest_totals_symbol_and_directory_guards(self):
        root = self.single([event(START)])
        pin, symbols, pages, count = funding.SNAPSHOT
        with (
            patch.object(funding, "SNAPSHOT", (pin, symbols, pages, count + 1)),
            self.assertRaises(ValueError),
        ):
            list(funding.load_events(root))
        with (
            patch.object(Path, "is_junction", return_value=True),
            self.assertRaises(ValueError),
        ):
            list(funding.load_events(root))
        bad = self.archive({"../BTCUSDT": ({START: []}, 0, "empty")})
        with self.assertRaises(ValueError):
            list(funding.load_events(bad))

    def test_pins_query_sidecars_and_page_bytes_are_mandatory(self):
        root = self.single([event(START)])
        page = next((root / "raw").glob("*-*.json"))
        files = (
            root / "verified.json",
            root / "raw/request.json",
            page,
            page.with_suffix(".sha256"),
        )
        for path in files:
            saved = path.read_bytes()
            path.write_bytes(saved + b" ")
            with self.assertRaises(ValueError):
                list(funding.load_events(root))
            path.write_bytes(saved)
        page.unlink()
        with self.assertRaises(ValueError):
            list(funding.load_events(root))
        self.assertFalse(page.exists())


class FundingSampleTests(unittest.TestCase):
    def test_cutoff_is_strict_freshness_inclusive_and_age_from_decision(self):
        t = np.array([START - 1, START, START + 1])
        decisions = np.array([START // 1000 + 900, START // 1000 + 901])
        x = funding.sample(
            t, np.array([0.1, 0.2, 0.3]), np.array([10, 20, 30]), decisions
        )
        self.assertEqual(funding.COLUMNS, ("rate", "sum24", "sum7", "mark", "age_h"))
        np.testing.assert_allclose(
            x,
            [
                [0.1, np.nan, np.nan, 10, 0.25 + 1 / HOUR],
                [0.3, np.nan, np.nan, 30, 0.25 + 999 / HOUR],
            ],
        )
        t = np.array([START])
        decisions = START // 1000 + 900 + np.array([9 * 3600, 9 * 3600 + 1, 0])
        x = funding.sample(t, np.array([0.0]), np.array([np.nan]), decisions)
        np.testing.assert_array_equal(x[0], [0.0, np.nan, np.nan, np.nan, 9.25])
        self.assertTrue(np.isnan(x[1:]).all())

    def test_day_and_week_left_edges_included_no_future_values_or_older_mark(self):
        t = START + np.arange(-176, 9, 8) * HOUR
        rates = np.full(t.shape, 0.0001)
        rates[[0, -2, -1]] = 0.9
        marks = np.ones(len(t))
        marks[-3] = np.nan
        d = np.array([START // 1000 + 900])
        x = funding.sample(t, rates, marks, d)
        np.testing.assert_array_equal(x, [[0.0001, 0.0003, 0.0021, np.nan, 8.25]])
        np.testing.assert_array_equal(
            x, funding.sample(t[:-2], rates[:-2], marks[:-2], d)
        )

    def test_window_edges_and_internal_gap_can_invalidate_sums_independently(self):
        d = np.array([START // 1000 + 900])

        def sums(hours, offset=0):
            t = START + np.array(hours) * HOUR
            t[0] += offset
            rates = np.full(len(t), 0.01)
            return funding.sample(t, rates, np.ones(len(t)), d)[0, 1:3]

        np.testing.assert_array_equal(sums([-15, -6]), [0.02, np.nan])
        self.assertTrue(np.isnan(sums([-15, -6], 1)).all())
        self.assertTrue(np.isnan(sums([-15, -6], -1)).all())
        week = list(range(-168, 0, 8))
        week.remove(-40)
        np.testing.assert_array_equal(sums(week), [0.03, np.nan])
        week.remove(-16)
        self.assertTrue(np.isnan(sums(week)).all())

    def test_empty_inputs_and_malformed_arrays(self):
        t = np.array([], dtype=np.int64)
        empty = np.array([])
        self.assertEqual(funding.sample(t, empty, empty, t).shape, (0, 5))
        self.assertTrue(np.isnan(funding.sample(t, empty, empty, np.array([0]))).all())
        for stamps, rates, marks, decisions in (
            ([0, 0], [0, 0], [1, 1], [0]),
            ([1, 0], [0, 0], [1, 1], [0]),
            ([0], [np.nan], [1], [0]),
            ([0], [1], [1], [0]),
            ([0], [0], [np.inf], [0]),
            ([0], [0], [-1], [0]),
            ([0], [], [1], [0]),
            ([0], [0], [1], [[0]]),
            ([0], [0], [1], [2**63 - 1]),
        ):
            with self.assertRaises(ValueError):
                funding.sample(*map(np.asarray, (stamps, rates, marks, decisions)))

    def test_irregular_series_matches_independent_window_scan(self):
        rng = np.random.default_rng(602)
        periods = rng.choice([1, 4, 8], size=220)
        periods[[50, 130, 180]] = 12
        t = START + np.cumsum(periods) * HOUR + rng.integers(0, 15, len(periods))
        units = rng.integers(-100000, 100000, len(t))
        marks = rng.uniform(0.01, 100, len(t))
        marks[::7] = np.nan
        d = np.arange(START // 1000, t[-1] // 1000 + 86400, 14400)
        rng.shuffle(d)
        expected = np.full((len(d), 5), np.nan)
        for i, decision in enumerate(d):
            cut = (decision - 900) * 1000
            recent = np.flatnonzero((t >= cut - 9 * HOUR) & (t < cut))
            if not len(recent):
                continue
            last = recent[-1]
            expected[i, [0, 3, 4]] = (
                units[last] / 10**8,
                marks[last],
                (decision * 1000 - t[last]) / HOUR,
            )
            for column, width in ((1, 24), (2, 168)):
                start = cut - width * HOUR
                inside = (t >= start) & (t < cut)
                if max(np.diff([start, *t[inside], cut])) <= 9 * HOUR:
                    expected[i, column] = sum(units[inside]) / 10**8
        actual = funding.sample(t, units / 10**8, marks, d)
        np.testing.assert_array_equal(actual, expected)

    def test_narrow_numeric_types_are_accumulated_without_overflow(self):
        t = START + np.arange(-24, 0, 8) * HOUR
        d = np.array([START // 1000 + 900], dtype=np.int32)
        for rates in (
            np.zeros(3, dtype=np.int32),
            np.full(3, 0.0001, dtype=np.float32),
        ):
            x = funding.sample(t, rates, np.ones(3), d)
            self.assertAlmostEqual(x[0, 1], rates.sum(dtype=np.float64), places=15)
