"""The research reader is offline by default and never overwrites a packet."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from test_launch_okx_source import candle, response

from research_launch_okx_capture import capture, name, parameters
from research_launch_okx_source import STOP, TICK_MS, WARM, active


class Captures(unittest.TestCase):
    def test_only_pinned_symbols_and_historical_times(self):
        obj = active()["BTC"]
        self.assertEqual(
            parameters(obj, STOP),
            {
                "instId": "BTC-USDT",
                "bar": "5m",
                "limit": "300",
                "after": str(STOP * TICK_MS),
            },
        )
        self.assertRaises(ValueError, parameters, obj, WARM)
        self.assertRaises(ValueError, parameters, obj, STOP + 1)
        self.assertEqual(name(obj), "5m-BTC-USDT.gz")

    def test_resume_and_hash_check(self):
        obj = active()["ETH"]
        with TemporaryDirectory() as t:
            p = Path(t)
            self.assertRaises(FileNotFoundError, capture, p, obj, None)
            f = Mock()
            f.read.side_effect = [
                response([candle(STOP - 1)]),
                response([candle(WARM)]),
            ]
            record = capture(p, obj, f)
            self.assertEqual(f.read.call_count, 2)
            self.assertEqual(record, capture(p, obj, None))
            (p / name(obj)).write_bytes(b"bad")
            with self.assertRaises((ValueError, OSError)):
                capture(p, obj, f)
            self.assertEqual(f.read.call_count, 2)
