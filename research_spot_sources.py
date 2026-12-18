"""Validate and align public snapshots on the decision clock. Local files only."""
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from research_spot_portfolio import DAY, Tape, Terms

FOUR_HOURS = 14400
FLOW_START = 1641168000  # 2022-01-03 00:00 UTC
FLOW_END = 1797206400  # 2026-12-14 00:00 UTC
CROWD = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
FLOW = CROWD + ("XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT",
                "AVAXUSDT", "DOTUSDT", "BNBUSDT", "NEARUSDT")


def verify_files(root: Path, expected: dict[str, str]) -> None:
    for name in ("daily.npz", "terms.json", "coverage.json", "spot.npz", "perp.npz", "panel.npz"):
        with (root/name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected[name]:
                raise ValueError(f"Different market data in {name}")


def validate_daily(a: np.ndarray, start: int, end: int) -> None:
    if a.ndim != 2 or a.shape[1] != 9 or not len(a) or np.any(np.isinf(a)):
        raise ValueError("Invalid daily matrix")
    t, o, h, low, c, base, quote, buy, fill = a.T
    valid = np.isfinite(c)
    if (t[0] < start or t[-1] >= end or np.any((t-start) % DAY) or np.any(np.diff(t) <= 0)
            or np.any(np.isfinite(a[:, 1:8]) != valid[:, None]) or np.any(fill <= 0)
            or np.any(~valid & ~np.isfinite(fill))):
        raise ValueError("Unaligned or incomplete daily observations")
    tol = np.maximum(.01, 1e-6 * quote)
    if (np.any(low <= 0) or np.any(low > np.minimum(o, c)) or np.any(h < np.maximum(o, c))
            or np.any(base <= 0) or np.any(quote <= 0) or np.any(buy < 0) or np.any(buy > quote)
            or np.any(quote < low*base-tol) or np.any(quote > h*base+tol)):
        raise ValueError("Inconsistent daily prices or turnover")


def load_spot(root: Path, survivors_only: bool = False) -> Tape:
    coverage = json.loads((root/"coverage.json").read_bytes())
    terms = json.loads((root/"terms.json").read_bytes())
    start, end = coverage["start"], coverage["end"]
    if not 0 < end-start <= 20*366*DAY or (end-start) % DAY:
        raise ValueError("Bad daily limits")
    with np.load(root/"daily.npz", allow_pickle=False) as data:
        if sorted(data.files) != sorted(terms):
            raise ValueError("Need one set of trading rules per symbol")
        symbols = tuple(s for s in sorted(data.files)
                        if not survivors_only or coverage["symbols"][s]["current"] == "TRADING")
        rules = tuple(Terms(*[Decimal(str(z)) for z in terms[k]]) for k in symbols)
        fields = np.full((8, (end-start)//DAY, len(symbols)), np.nan)
        for j, k in enumerate(symbols):
            a = data[k]
            validate_daily(a, start, end)
            indices = ((a[:, 0]-start)/DAY).astype(int)
            fields[:, indices, j] = a[:, 1:].T
    fields.flags.writeable = False
    return Tape(start, symbols, rules, fields)


def flow_change(rows: np.ndarray, decisions: np.ndarray) -> np.ndarray:
    """Trailing 3-day taker-buy quote share minus the prior 28 days; no partial windows."""
    if rows.ndim != 2 or rows.shape[1] != 10 or not np.isfinite(rows).all():
        raise ValueError("Invalid spot or perpetual input")
    t, quote, buy = rows[:, [0, 6, 9]].T
    if (np.any(t % FOUR_HOURS) or np.any(np.diff(t) <= 0)
            or np.any(quote < 0) or np.any(buy < 0) or np.any(buy > quote+.01)):
        raise ValueError("Invalid spot or perpetual taker flows")
    out = np.full(len(decisions), np.nan)
    # First excluded bar. The latest allowed close is at 20:00 UTC, an hour before midnight MSK.
    cut = decisions - decisions % FOUR_HOURS
    end = t.searchsorted(cut)
    n = 31*6
    for j in np.flatnonzero(end >= n):
        b = end[j]
        if t[b-n] != cut[j]-n*FOUR_HOURS or t[b-1]+FOUR_HOURS != cut[j] or np.any(quote[b-n:b] <= 0):
            continue
        change = b-3*6
        out[j] = (buy[change:b].sum()/quote[change:b].sum()
                  - buy[b-n:change].sum()/quote[b-n:change].sum())
    return out


def positioning(grid: np.ndarray, raw: np.ndarray, decisions: np.ndarray) -> np.ndarray:
    """Ratios are observations, not tradable portfolio returns. Use no next observation."""
    if (grid.ndim != 1 or np.any(grid % FOUR_HOURS) or np.any(np.diff(grid) != FOUR_HOURS)
            or raw.shape != (len(grid), 7) or np.any(np.isinf(raw)) or np.any(raw[:, 1:] < 0)):
        raise ValueError("Invalid crowd panel")
    obs, positions, _, accounts, _, units, _ = raw.T
    if (np.any(obs > grid) or np.any(obs < grid-900)
            or np.any(~np.isfinite(obs) & np.isfinite(raw[:, 1:]).any(axis=1))):
        raise ValueError("Observation outside its publication bucket")
    out = np.full((len(decisions), 3), np.nan)
    cut = decisions - decisions % FOUR_HOURS
    # Observations are snapshots. Do not select any timestamp less than an hour old.
    i = grid.searchsorted(cut)
    for j in np.flatnonzero((i >= 42) & (i < len(grid))):
        b = i[j]
        if grid[b] != cut[j] or decisions[j]-grid[b] < 3600:
            continue
        a = b-42
        for col, x in enumerate((positions, accounts, units)):
            if x[b] > 0 and x[a] > 0:
                out[j, col] = np.log(x[b]/x[a])
    return out


@dataclass(frozen=True)
class Extra:
    liquid: tuple[int, ...]
    trio: tuple[int, ...]
    spot: np.ndarray
    perp: np.ndarray
    crowd: np.ndarray


def supplementary(root: Path, tape: Tape) -> Extra:
    ids = tuple(tape.symbols.index(s) for s in FLOW)
    days = tape.start + np.arange(tape.bars.shape[1])*DAY
    changes = []
    for name in ("spot.npz", "perp.npz"):
        with np.load(root/name, allow_pickle=False) as data:
            if set(data.files) != set(FLOW):
                raise ValueError("Wrong pool for flow analysis")
            changes.append(np.column_stack([flow_change(data[s], days) for s in FLOW]))
    with np.load(root/"panel.npz", allow_pickle=False) as data:
        cols = ["obs_ts", "top_position", "top_account", "global_account", "taker_ratio", "oi_base", "oi_quote"]
        if data["columns"].tolist() != cols or not np.array_equal(data["t"], np.arange(FLOW_START, FLOW_END, FOUR_HOURS)):
            raise ValueError("Unknown observation grid")
        crowd = np.stack([positioning(data["t"], data[s], days) for s in CROWD], axis=1)
    return Extra(ids, ids[:len(CROWD)], changes[0], changes[1], crowd)
