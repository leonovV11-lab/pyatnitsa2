"""Join the full historical selection panel to the prespecified two-week extension."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from research_experts_data import DAY, WARM, Market, load
from research_options_data import verified
from research_spot_portfolio import midnight

EARLY = midnight("2022-01-03")
START = midnight("2024-01-01")
TEST = midnight("2024-12-30")
EXTEND = midnight("2026-11-30")
END = midnight("2026-12-14")
BURN = 156
TAIL = 2


def join(a: Market, b: Market, names: tuple[str, ...], fresh: np.ndarray) -> Market:
    first, part = divmod(EARLY - a.first, DAY)
    if (
        a.venue != "binance"
        or b.venue != "binance"
        or first < 0
        or part
        or a.first + a.days * DAY != START
        or b.first != START
        or b.first + b.days * DAY != EXTEND
        or a.names != b.names
        or b.names != names
        or fresh.shape != (TAIL * 7, len(names), 9)
        or fresh.dtype != np.float64
        or not np.array_equal(a.x[-WARM:], b.x[:WARM], equal_nan=True)
    ):
        raise ValueError("Inconsistent spot windows, history, instruments or dates")
    return Market(
        "binance", EARLY, names, np.concatenate((a.x[first:], b.x[WARM:], fresh))
    )


def test_window(m: Market) -> Market:
    if m.first != EARLY or m.first + m.days * DAY != END or m.venue != "binance":
        raise ValueError("Incorrect extended sample")
    return Market("binance", TEST, m.names, m.x[BURN * 7 :])


def extension(root: Path) -> tuple[tuple[str, ...], np.ndarray]:
    f = root / "extension.npz"
    verified(f)
    with np.load(f, allow_pickle=False) as t:
        if (
            set(t.files) != {"first", "names", "x"}
            or t["first"].shape
            or t["first"].dtype.kind != "i"
            or int(t["first"]) != EXTEND
            or t["names"].dtype.kind != "U"
        ):
            raise ValueError("Unexpected extension archive")
        return tuple(t["names"].tolist()), t["x"]


def market(root: Path) -> Market:
    folder = root.resolve().parent.parent / "experts" / "data"
    names, tail = extension(root)
    if len(names) != 708:
        raise ValueError("Unregistered number of assets")
    return join(load(folder, "earlier"), load(folder, "wide"), names, tail)
