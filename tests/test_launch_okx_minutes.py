"""Fixed OKX spot one-minute windows for V20 fill attribution only."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from research_launch_okx_minutes import (
    close_index,
    receive,
    request_for,
    unroll,
    windows,
)
from research_launch_okx_source import START, STOP, TICK_MS, active, sha


def response(before, n):
    out = [
        [str(before * TICK_MS - m * 60_000), "1", "1.2", "0.8", "1", "5", "5", "5", "1"]
        for m in range(1, n + 1)
    ]
    return json.dumps({"code": "0", "data": out}).encode()


class MinuteTest(unittest.TestCase):
    def test_jobs_use_only_the_two_registered_decision_sets(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            orders = p / "orders.csv"
            with orders.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["policy", "tick", "symbol", "order"])
                for k in ["analog", "forced", "liquid"]:
                    w.writerow([k, START, "BTC-USDT", 0])
                w.writerow(["forced", START + 72, "ETH-USDT", 1])
            (p / "summary.json").write_text(
                json.dumps(
                    {
                        "sha256": {"orders.csv": sha(orders.read_bytes())},
                        "first": "2026-12-15T00:00+03:00",
                        "stop": "2026-12-29T00:00+03:00",
                        "venue": "OKX spot",
                    }
                )
            )
            self.assertEqual(windows(p), [(START, "BTC"), (START + 72, "ETH")])
            orders.write_bytes(orders.read_bytes() + b"\n")
            self.assertRaises(ValueError, windows, p)

    def test_registered_dates_and_no_arbitrary_queries(self):
        btc = active()["BTC"]
        self.assertEqual(
            request_for(btc, START, 10),
            {
                "instId": "BTC-USDT",
                "after": str((START + 2) * TICK_MS),
                "limit": "10",
                "bar": "1m",
            },
        )
        self.assertEqual(request_for(btc, STOP - 72, 30)["after"], str(STOP * TICK_MS))
        for when, n in [(START, 11), (START - 72, 10), (START + 1, 30), (STOP, 10)]:
            self.assertRaises(ValueError, request_for, btc, when, n)

    def test_reject_holes_unavailable_prices_and_tampering(self):
        end = START + 2
        raw = response(end, 10)
        z = unroll(raw, end, 10)
        self.assertEqual(z.shape, (10, 7))
        for idx, value in [
            (0, str(end * TICK_MS)),
            (0, str(end * TICK_MS - 120000)),
            (8, "0"),
            (6, "12"),
            (4, "0"),
        ]:
            info = json.loads(raw)
            info["data"][0][idx] = value
            self.assertRaises(ValueError, unroll, json.dumps(info).encode(), end, 10)
        self.assertRaises(ValueError, unroll, response(end, 9), end, 10)
        self.assertRaises(ValueError, unroll, response(end, 30), end, 10)

    def test_store_recheck_and_fail_closed(self):
        btc = active()["BTC"]
        with TemporaryDirectory() as td:
            p = Path(td)
            self.assertRaises(FileNotFoundError, receive, p, btc, START, 10, None)
            m = Mock()
            m.read_minute.return_value = response(START + 2, 10)
            one = receive(p, btc, START, 10, m)
            self.assertEqual(one, receive(p, btc, START, 10, None))
            self.assertEqual(m.read_minute.call_count, 1)
            q = next(p.glob("*.json"))
            q.write_bytes(q.read_bytes() + b" ")
            self.assertRaises(ValueError, close_index, p, [one])
