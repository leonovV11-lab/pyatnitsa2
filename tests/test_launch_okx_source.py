"""Validate public OKX 5-minute rows, membership and page bounds."""

import gzip
import json
import unittest

from research_launch_okx_source import (
    START,
    STOP,
    TICK_MS,
    WARM,
    active,
    decode,
    instruments,
    parse,
    prepare,
)


def candle(t, **changes):
    r = [str(t * TICK_MS), "10", "11", "8", "9", "2", "19", "19", "1"]
    for k, v in changes.items():
        r[int(k)] = v
    return r


def response(rows):
    return json.dumps({"data": rows, "code": "0", "msg": ""}).encode()


class SourceTest(unittest.TestCase):
    def test_tape_ends_are_explicit_and_calendar_gaps_remain(self):
        from research_launch_okx_source import RANGES, first_tick

        no_data = b'{"code":"0","data":[],"msg":""}'
        i = active()["AGLD"]
        first = first_tick(i, "Q9")
        stop = RANGES["Q9"][1]
        raw = response([candle(stop - 1), candle(5435532)])
        slots, _, receipt = decode(i, prepare(i, [raw, no_data]), "Q9")
        self.assertEqual(len(slots), 2)
        self.assertEqual(receipt["missing"], stop - first - 2)
        self.assertEqual(
            receipt["pages"][-1],
            [
                5435532,
                "fc24d69479edbb84f22c7d5bd4525349734056ad3baf7a5adf7e553f68c06a3a",
                0,
            ],
        )
        self.assertEqual(receipt["no_earlier_data"], 5435532)
        for pages in (
            [raw],
            [no_data],
            [raw, no_data + b" "],
            [raw, no_data, no_data],
            [response([candle(5435533)]), no_data],
        ):
            self.assertRaises(ValueError, decode, i, prepare(i, list(pages)), "Q9")
        j = active()["BTC"]
        self.assertRaises(ValueError, decode, j, prepare(j, [raw, no_data]), "Q9")
        self.assertRaises(ValueError, parse, no_data, 5435532)

    def test_checked_clock_gaps_apply_only_to_the_reviewed_instruments(self):
        import research_launch_okx_source as source

        no_data = b'{"code":"0","data":[],"msg":""}'
        confirmed = {
            ("S22W", "GALFT"): 5519892,
            ("S22B", "LDO"): 5540376,
        }
        self.assertEqual(
            {k: t for k, t in source.ARCHIVE_START.items() if k[0].startswith("S")},
            confirmed,
        )
        self.assertEqual(len(source.ARCHIVE_START), 14 + len(confirmed))
        for (label, coin), tick in source.ARCHIVE_START.items():
            i = active()[coin]
            self.assertGreater(tick, source.first_tick(i, label))
            self.assertTrue(source.known_end(i, label, tick, no_data))
            self.assertFalse(source.known_end(i, label, tick - 1, no_data))
            self.assertFalse(source.known_end(i, "O", tick, no_data))
            self.assertFalse(source.known_end(i, label, tick, no_data + b" "))

    def test_unconfirmed_exception_drops_only_exact_row_of_pinned_page(self):
        from unittest.mock import patch

        import research_launch_okx_source as s

        data = response(
            [
                candle(STOP - 1),
                candle(STOP - 2, **{"8": "0"}),
                candle(STOP - 3),
                candle(WARM),
            ]
        )
        i = active()["FLOW"]
        p = {("FLOW-USDT", STOP): (s.sha(data), (STOP - 2) * TICK_MS)}
        with patch.object(s, "QUARANTINE", p):
            slots, _, info = decode(i, prepare(i, [data]))
            self.assertEqual(slots.tolist(), [0, STOP - WARM - 3, STOP - WARM - 1])
            self.assertEqual(info["excluded_ms"], [(STOP - 2) * TICK_MS])
            self.assertRaises(ValueError, decode, i, prepare(i, [data + b" "]))
            other = active()["BTC"]
            self.assertRaises(ValueError, decode, other, prepare(other, [data]))
            p[("FLOW-USDT", STOP)] = (s.sha(data), (STOP - 1) * TICK_MS)
            self.assertRaises(ValueError, decode, i, prepare(i, [data]))

    def test_unfinished_bars_are_scoped_to_specific_symbols_and_pinned_pages(self):
        import research_launch_okx_source as s

        for symbol, digest in (
            (
                "FLOW",
                "1709bbbd3a777c50cca04159358a576bdbe4f7405c2a90bf6a8d96f09b646f71",
            ),
            ("SUI", "55686799c795ff5f4908b919e40842737a848d11e3f8acae499fe3747566514b"),
        ):
            i = active()[symbol]
            self.assertEqual(
                s.QUARANTINE.get((i.symbol, 5983872)), (digest, 1795102500000)
            )
            self.assertRaises(
                ValueError, s.page, i, response([candle(5983871)]), 5983872
            )
            ids, _, excluded = s.page(i, response([candle(5983871)]), 5983873)
            self.assertEqual(list(ids), [5983871])
            self.assertFalse(excluded)

    def test_snapshot_known_before_first_decision(self):
        listing = instruments()
        self.assertEqual(len(listing), 497)
        x = active()
        self.assertEqual(len(x), 286)
        self.assertIn("BTC", x)
        self.assertNotIn("SD", x)
        self.assertNotIn("XAAPL", x)
        self.assertNotIn("XAUT", x)
        self.assertNotIn("USDC", x)
        self.assertEqual(START - WARM, 697 * 12)
        self.assertEqual(STOP - START, 14 * 288)

    def test_spot_quote_currency_and_confirmation(self):
        t = STOP - 1
        ids, bar = parse(response([candle(t), candle(t - 2)]), STOP)
        self.assertEqual(list(ids), [t, t - 2])
        self.assertEqual(list(bar[0, :7]), [10.0, 11.0, 8.0, 9.0, 2.0, 19.0, 1.0])
        for k, v in [
            (8, "0"),
            (6, "1"),
            (1, "NaN"),
            (3, "10"),
            (4, "1"),
            (7, "0"),
            (2, "-4"),
            (0, str(t * TICK_MS + 1)),
        ]:
            with self.subTest(k=k, v=v):
                self.assertRaises(
                    ValueError, parse, response([candle(t, **{str(k): v})]), STOP
                )
        self.assertRaises(ValueError, parse, response([candle(t), candle(t)]), STOP)
        self.assertRaises(ValueError, parse, response([candle(STOP)]), STOP)

    def test_packet_rejects_foreign_or_unfinished_history(self):
        i = active()["BTC"]
        a = prepare(i, [response([candle(STOP - 1), candle(WARM)])])
        slots, _bars, m = decode(i, a)
        self.assertEqual(slots.tolist(), [0, STOP - WARM - 1])
        self.assertEqual(m["missing"], STOP - WARM - 2)
        self.assertEqual(m["rows"], 2)
        self.assertRaises(ValueError, decode, active()["ETH"], a)
        self.assertRaises(
            ValueError, decode, i, prepare(i, [response([candle(STOP - 1)])])
        )
        self.assertRaises(ValueError, decode, i, a + gzip.compress(b"x"))
        self.assertRaises(
            ValueError,
            decode,
            i,
            prepare(
                i,
                [
                    response([candle(STOP - 1)]),
                    response([candle(STOP - 1), candle(WARM)]),
                ],
            ),
        )

    def test_quote_value_must_be_bounded_by_actual_trades(self):
        for usd in ("0.01", "15.9", "22.0001", "5000"):
            self.assertRaises(
                ValueError,
                parse,
                response([candle(START, **{"6": usd, "7": usd})]),
                START + 1,
            )
        ids, _ = parse(
            response([candle(START, **{"6": "22.000000001", "7": "22.000000001"})]),
            START + 1,
        )
        self.assertEqual(ids[0], START)

    def test_zero_volume_has_no_fill_capacity(self):
        _, bars = parse(
            response([candle(START, **{"5": "0", "6": "0", "7": "0"})]), START + 1
        )
        self.assertEqual(bars[0, 6], 0)
