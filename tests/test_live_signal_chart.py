import math
import unittest
from datetime import UTC, datetime, timedelta
from io import BytesIO

from PIL import Image

from live_signal_chart import render_signal_chart

_LEVELS = {"price": 101.5, "stop": 99.0, "tp1": 105.0, "tp2": 108.0}


def candles():
    start = datetime(2026, 11, 29, 8, tzinfo=UTC)
    return [
        {"time": (start + timedelta(minutes=5 * index)).isoformat(),
         "open": opening, "high": high, "low": low, "close": close}
        for index, (opening, high, low, close) in enumerate([
            (100.0, 101.1, 99.5, 101.0),
            (101.0, 101.8, 100.2, 100.3),
            (100.3, 102.0, 100.1, 101.5),
        ])
    ]


class LiveSignalChartTests(unittest.TestCase):
    def test_renders_market_candles_and_levels_as_a_compact_png(self):
        png = render_signal_chart("BTC/USDT", candles(), _LEVELS)
        self.assertIsNotNone(png)
        assert png is not None
        self.assertLess(len(png), 100_000)
        with Image.open(BytesIO(png)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreaterEqual(image.width, 800)
            self.assertGreaterEqual(image.height, 400)
            self.assertGreater(len(image.getcolors(maxcolors=10_000) or []), 25)

        self.assertEqual(png, render_signal_chart("BTC/USDT", candles(), _LEVELS))
        self.assertNotEqual(png, render_signal_chart("BTC/USDT", candles(), {**_LEVELS, "stop": 98.5}))

    def test_uses_entry_ceiling_when_provided(self):
        self.assertEqual(
            render_signal_chart("BTC/USDT", candles(), {**_LEVELS, "entry_max": 101.0}),
            render_signal_chart("BTC/USDT", candles(), {**_LEVELS, "price": 101.0}),
        )
        self.assertIsNone(render_signal_chart("BTC/USDT", candles(), {**_LEVELS, "entry_max": 106.0}))

    def test_returns_no_chart_for_incomplete_or_invalid_market_snapshot(self):
        gaps = candles()
        gaps[1]["time"] = "2026-11-29T08:06:00+00:00"
        samples = [
            [],
            [candles()[0]],
            candles()[::-1],
            gaps,
            [*candles()[:2], {**candles()[2], "time": "2026-11-29T08:10:00"}],
            [*candles()[:2], {**candles()[2], "high": 100.2}],
            [*candles()[:2], {**candles()[2], "open": math.inf}],
        ]
        for data in samples:
            with self.subTest(data=data):
                self.assertIsNone(render_signal_chart("BTC/USDT", data, _LEVELS))

        for levels in ({"price": 101.5}, {**_LEVELS, "stop": math.nan}, {**_LEVELS, "tp2": 101.5}):
            with self.subTest(levels=levels):
                self.assertIsNone(render_signal_chart("BTC/USDT", candles(), levels))
        self.assertIsNone(render_signal_chart("", candles(), _LEVELS))
