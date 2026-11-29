"""Render a Telegram chart from the same closed candles used by the signal."""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from io import BytesIO
from itertools import pairwise

from PIL import Image, ImageDraw, ImageFont

_SYMBOL = re.compile(r"[A-Z0-9]{1,16}/[A-Z0-9]{1,10}")
_SIZE = (940, 540)
_LEFT, _TOP, _RIGHT, _BOTTOM = 36, 105, 690, 441
_BACKGROUND = "#0d1523"
_PANEL = "#111d2d"
_GRID = "#29384a"
_TEXT = "#f0f6ff"
_MUTED = "#9cadc4"
_ENTRY = "#8ab9ff"
_STOP = "#ff8799"
_TARGET = "#77e1bc"
_UP = "#3ed1a1"
_DOWN = "#ff826d"


@dataclass(frozen=True, slots=True)
class _Candle:
    time: datetime
    opening: float
    high: float
    low: float
    close: float


def _positive(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Invalid price type")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Invalid price")
    return result


def _read_candle(row: Mapping[str, object]) -> _Candle:
    raw_time = row["time"]
    if not isinstance(raw_time, str):
        raise TypeError("Invalid candle time type")
    stamp = datetime.fromisoformat(raw_time)
    if stamp.utcoffset() is None:
        raise ValueError("Candle time lacks UTC offset")
    opening, high, low, close = (_positive(row[key]) for key in ("open", "high", "low", "close"))
    if not low <= min(opening, close) <= max(opening, close) <= high:
        raise ValueError("Invalid candle prices")
    return _Candle(stamp.astimezone(UTC), opening, high, low, close)


def render_signal_chart(
    symbol: str,
    bars: Sequence[Mapping[str, object]] | None,
    levels: Mapping[str, object],
) -> bytes | None:
    """Return an in-memory PNG, or no chart when the market snapshot is incomplete."""
    if not _SYMBOL.fullmatch(symbol) or not bars or len(bars) < 2:
        return None
    try:
        candles = [_read_candle(row) for row in bars[-18:]]
        entry = _positive(levels["entry_max"] if "entry_max" in levels else levels["price"])
        stop, target_one, target_two = (_positive(levels[key]) for key in ("stop", "tp1", "tp2"))
    except (KeyError, OverflowError, TypeError, ValueError):
        return None
    if not stop < entry < target_one < target_two:
        return None
    if any(later.time - earlier.time != timedelta(minutes=5) for earlier, later in pairwise(candles)):
        return None

    low = min(stop, *(candle.low for candle in candles))
    high = max(target_two, *(candle.high for candle in candles))

    def y(price: float) -> int:
        fraction = (price - low) / (high - low)
        return round(_BOTTOM - 17 - fraction * (_BOTTOM - _TOP - 34))

    def x(index: int) -> int:
        return round(_LEFT + (index + 0.5) * (_RIGHT - _LEFT) / len(candles))

    image = Image.new("RGB", _SIZE, _BACKGROUND)
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=38)
    label = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=19)

    draw.text((_LEFT, 23), symbol, fill=_TEXT, font=title)
    draw.text((_LEFT, 73), "5m  |  closed candles", fill=_MUTED, font=small)
    draw.rectangle((_LEFT, _TOP, _RIGHT, _BOTTOM), fill=_PANEL, outline=_GRID)
    for index in range(1, 5):
        grid_y = _TOP + index * (_BOTTOM - _TOP) // 5
        draw.line((_LEFT, grid_y, _RIGHT, grid_y), fill=_GRID)

    main_levels = [
        (target_two, "TP2", _TARGET),
        (target_one, "TP1", _TARGET),
        (entry, "ENTRY", _ENTRY),
        (stop, "STOP", _STOP),
    ]
    previous_label_y = _TOP - 28
    for index, (price, name, color) in enumerate(main_levels):
        mark = y(price)
        # Keep the numeric labels readable when targets or entry are close together.
        floor = previous_label_y + 28
        ceiling = _BOTTOM - 28 * (len(main_levels) - 1 - index)
        label_y = max(floor, min(mark, ceiling))
        previous_label_y = label_y
        for segment in range(_LEFT, _RIGHT, 15):
            draw.line((segment, mark, min(segment + 8, _RIGHT), mark), fill=color)
        draw.line([(_RIGHT, mark), (_RIGHT + 14, mark), (_RIGHT + 22, label_y)], fill=color)
        draw.text((_RIGHT + 30, label_y), f"{name}  {price:.9g}", fill=color, font=label, anchor="lm")

    body_width = min(13, (_RIGHT - _LEFT) // (3 * len(candles)))
    for index, candle in enumerate(candles):
        center = x(index)
        up = candle.close >= candle.opening
        color = _UP if up else _DOWN
        top = y(max(candle.opening, candle.close))
        bottom = max(top + 2, y(min(candle.opening, candle.close)))
        draw.line((center, y(candle.high), center, y(candle.low)), fill=color, width=2)
        draw.rectangle((center - body_width, top, center + body_width, bottom), fill=color)

    for index in sorted({0, len(candles) // 2, len(candles) - 1}):
        draw.text((x(index), _BOTTOM + 18), candles[index].time.strftime("%H:%M"),
                  fill=_MUTED, font=small, anchor="mt")
    draw.text((_LEFT, 503), "Candle open time (UTC)", fill=_MUTED, font=small)

    with BytesIO() as stream:
        image.save(stream, format="PNG", optimize=True)
        return stream.getvalue()
