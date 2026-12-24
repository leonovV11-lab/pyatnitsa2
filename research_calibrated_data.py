"""Dated local inputs. Four added USD₮ spot panels and the unchanged original tapes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_forecast_data import EXTRA, FIRST, VENUES, WARM, Panel, hashes, load
from research_relay_study import digest

NEW = ("bitget", "bybit", "kucoin", "okx")
ALL = ("binance", *NEW)


class Extended(Panel):
    """Reuse v1's venue-independent schema checks without modifying its frozen sources."""

    def __post_init__(self):
        if self.venue not in ALL:
            raise ValueError("Unregistered venue")
        if self.venue in VENUES:
            super().__post_init__()
        else:
            # The original schema whitelists four strings. Validate only the numeric tape
            # and names with its first schema key. Never store or trade the temporary view.
            Panel(VENUES[0], self.first, self.names, self.x)

    def section(self, first: int, weeks: int) -> Extended:
        start = self.index(first) - WARM
        if weeks <= 0 or start + 7 * weeks > self.days:
            raise ValueError("Partial horizon")
        return Extended(
            self.venue, first, self.names, self.x[start : start + WARM + weeks * 7]
        )


def compare_prefix(old: Panel, new: Panel):
    if (old.venue, old.first) != (new.venue, new.first) or old.days > new.days:
        raise ValueError("Old dates or venue changed")
    ids = [new.names.index(s) for s in old.names]
    if not np.array_equal(old.x, new.x[: len(old.x), ids, :], equal_nan=True):
        raise ValueError("Published prices changed")


def universe(v: str, s: str, added: set[str], transfer: set[str]) -> str:
    if v not in ALL or (s in added and s in transfer):
        raise ValueError("Unknown venue or repeated ticker")
    if v == "binance":
        return "original"
    if s in transfer:
        return "transfer"
    if s in added:
        return "added"
    return "anchor" if v == "bitget" else "original"


@dataclass(frozen=True)
class MarketSet:
    panels: dict[str, Panel]
    added: set[str]
    transfer: set[str]

    def group(self, v: str, s: str) -> str:
        return universe(v, s, self.added, self.transfer)


def fingerprints(folder: Path) -> dict:
    info = json.loads((folder / "supplement.json").read_bytes())
    if (
        info.get("version") != 2
        or info.get("first") != FIRST
        or info.get("weeks") != EXTRA
    ):
        raise ValueError("Unexpected historical period")
    files = (
        "universe.json",
        "external.json",
        "quality.json",
        *(v + ".npz" for v in NEW),
    )
    more = {s: digest(folder / s) for s in files}
    previous = hashes(folder / "old")
    if more != info["hashes"] or previous != info["old"]:
        raise ValueError("Broken input digest")
    return {
        "old": previous,
        "more": more,
        "manifest": digest(folder / "supplement.json"),
    }


def read_inputs(folder: Path) -> MarketSet:
    fingerprints(folder)
    src = load(folder / "old")
    meta = json.loads((folder / "universe.json").read_bytes())
    secondary = json.loads((folder / "external.json").read_bytes())
    a = set(meta["fresh"])
    b = set(secondary["fresh"])
    original = set(meta["anchors"])
    if (
        (len(a), len(b), len(original)) != (120, 42, 38)
        or len(a | b | original) != 200
        or (
            len(meta["fresh"]) != 120
            or len(secondary["fresh"]) != 42
            or any(set(src[v].names) != original for v in VENUES if v != "binance")
        )
    ):
        raise ValueError("Changed universe or overlap")
    p = src["binance"]
    indices = [i for i, s in enumerate(p.names) if s in b]
    if np.isfinite(p.x[: p.index(FIRST), indices, 7]).any():
        raise ValueError("Transfer markets already visible at origin")
    out = {"binance": p}
    for v in NEW:
        with np.load(folder / (v + ".npz"), allow_pickle=False) as z:
            names = tuple(
                sorted(a | b | ({"BTC", "ETH"} if v == "bitget" else original))
            )
            if (
                set(z.files) != {"names", "first", "x"}
                or z["first"].item() != FIRST
                or z["names"].dtype.kind != "U"
                or tuple(z["names"].tolist()) != names
            ):
                raise ValueError("Unexpected panel header")
            ext = Extended(v, FIRST, names, z["x"])
        if ext.days != EXTRA * 7:
            raise ValueError("Partial venue")
        if v in src:
            compare_prefix(src[v], ext)
        out[v] = ext
    return MarketSet(out, a, b)
