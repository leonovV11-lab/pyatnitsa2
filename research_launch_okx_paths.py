"""Offline OKX clock, matured reference positions and separate hindsight bounds."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_carry_rank import WINDOW, decide
from research_launch_day_book import stamp
from research_launch_day_input import _root
from research_launch_day_source import DAY
from research_launch_day_trade import BASE
from research_launch_holdout_data import _file
from research_launch_okx_capture import ENDPOINT, name
from research_launch_okx_fills import HORIZON, Grid, extreme, outcome
from research_launch_okx_model import HOUR, Observation, View
from research_launch_okx_source import MAX_PACKED, PIN, STOP, WARM, active, decode


def load_history(root: Path, receipt: Path):
    if not _file(_root(receipt.parent, receipt.name)).exists():
        raise FileNotFoundError(receipt.name)
    manifest = json.loads(
        _read(_file(_root(receipt.parent, receipt.name)), 3_000_000),
        object_pairs_hook=_object,
    )
    items = active()
    if (
        manifest.get("endpoint") != ENDPOINT
        or manifest.get("instruments") != PIN
        or set(manifest.get("market", {})) != {i.symbol for i in items.values()}
    ):
        raise ValueError("wrong OKX source manifest")
    raw = np.full((STOP - WARM, len(items), 7), np.nan)
    for k, i in enumerate(items.values()):
        slots, data, info = decode(i, _read(_file(_root(root, name(i))), MAX_PACKED))
        if info != manifest["market"][i.symbol]:
            raise ValueError("OKX receipt mismatch for " + i.symbol)
        raw[slots, k] = data[:, :7]
    raw.setflags(write=False)
    grids = tuple(Grid.from_item(i) for i in items.values())
    return tuple(items), grids, raw, manifest


def strength(q: View, history):
    """Apply V19 ranks on OKX quotes, respecting the new asset order."""
    if history.shape != (WINDOW, HOUR, len(q.names), 7):
        raise ValueError("missing carry warm-up")
    labels = [s + "USDT" for s in q.names]
    perm = np.argsort(labels)
    price = history[:, -1, :, 3]
    paid = history[-24:, :, :, 5].sum(1)
    traded = history[-1, :, :, 6] > 0
    ok = traded[-1] & (traded.sum(0) >= 10)
    r = decide(
        q.tick, tuple(labels[j] for j in perm), price[:, perm], paid[:, perm], ok[perm]
    )
    # The calendar is a 6h comparison, never the original overnight portfolio.
    return np.array([perm[j] for j in r.targets if perm[j] in q.ids], dtype=np.int32)


def mature(v: View, z: np.ndarray, grids: tuple[Grid, ...], now: int):
    if (
        z.shape != (HORIZON, len(v.names), 7)
        or v.tick + HORIZON != now
        or len(grids) != len(v.names)
    ):
        raise ValueError("reference attempt cannot use an unfinished path")
    change = z[-1, v.ids, 3] / v.price[v.ids] - 1
    net = np.zeros(len(v.ids))
    fill = np.zeros(len(v.ids), dtype=bool)
    for j, i in enumerate(v.ids):
        budget = min(100.0, float(v.hour[i]) * 0.001)
        r = outcome(grids[i], float(v.price[i]), budget, z[:, i], BASE)
        net[j] = r.pnl / budget
        fill[j] = r.bought
    return Observation(v, change, net, fill)


def upper(v: View, z: np.ndarray):
    """Proven relaxation for a *single* scheduled 6h book, not for all trading.

    A funded entry costs at least max(open,VWAP)*(1+impact). At most the
    fraction (1-fee) can be sold. No partial sale can beat the maximum of
    the last six VWAPs after sale costs. Price rounding is adverse. Allocate
    as much as 10% to each of up to nine best positive ratios, leave idle
    cash uncharged, and ignore minimum sizes, capital fragmentation and depth.
    """
    if z.shape != (HORIZON, len(v.names), 7):
        raise ValueError("hindsight needs a complete horizon")
    out = {"tick": v.tick, "msk": stamp(v.tick), "eligible": len(v.ids)}
    seen = np.flatnonzero(np.isfinite(v.price) & (v.price > 0))
    for key, free in (("net", False), ("free", True)):
        rates = np.zeros(len(v.names))
        for i in seen:
            rates[i] = extreme(v.price[i], z[:, i], BASE, free=free)
        for label, idx in ((key, v.ids), ("market_free" if free else "market", seen)):
            pos = idx[rates[idx] > 0.0]
            best = pos[np.argsort(-rates[pos], kind="stable")[:9]]
            out[label] = math.fsum(rates[best]) * 0.1
            out[label + "_symbols"] = "|".join(v.names[j] for j in best)
            out[label + "_positive"] = len(pos)
    return out


def calendar(rows: list[dict]):
    if (
        not rows
        or len(rows) % 4
        or rows[0]["tick"] % DAY != DAY - 36
        or any(r["tick"] != rows[0]["tick"] + i * HORIZON for i, r in enumerate(rows))
    ):
        raise ValueError("missing, duplicate or incomplete opportunity windows")
    out = []
    for k in range(0, len(rows), 4):
        d: dict[str, float | str] = {"date": stamp(rows[k]["tick"])[:10]}
        for key in ("net", "free", "market", "market_free"):
            d[key] = math.prod(1 + r[key] for r in rows[k : k + 4]) - 1
        out.append(d)
    return out
