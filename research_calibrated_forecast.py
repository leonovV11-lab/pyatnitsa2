"""Score all available coins from as-of snapshots, with strictly lagged calibration updates."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import chain

from research_calibrated_data import ALL, NEW, MarketSet
from research_calibrated_model import (
    MIN_WEEKS,
    History,
    estimate,
    fill_sample,
    fit_context,
    profile,
)
from research_forecast_data import COMMON, EXTRA, FIRST, VENUES, WEEK, Panel
from research_forecast_model import Model, finite, fit
from research_forecast_parallel import forecasts, select

ROLL_IN = 102
START = FIRST - ROLL_IN * WEEK
EARLY = START + (MIN_WEEKS + 1) * WEEK
POLICIES = ("v1", "v2", "ungated")


@dataclass(frozen=True)
class Study:
    start: int
    weeks: int
    venues: tuple[str, ...]
    groups: tuple[str, ...]
    slots: int = 2

    def active(self, t: int) -> bool:
        return self.start <= t < self.start + self.weeks * WEEK

    def accepts(self, r: dict) -> bool:
        return (
            r["venue"] in self.venues
            and r["group"] in self.groups
            and self.active(r["stamp"])
        )


STUDIES = {
    "early": Study(EARLY, (FIRST - EARLY) // WEEK, ("binance",), ("original",), 4),
    "original": Study(FIRST, COMMON, VENUES, ("original",)),
    "all": Study(FIRST, EXTRA, ALL, ("original", "added", "transfer", "anchor")),
    "fresh": Study(FIRST, EXTRA, NEW, ("added", "transfer")),
    "transfer": Study(FIRST, EXTRA, NEW, ("transfer",)),
    "last": Study(FIRST + COMMON * WEEK, 1, VENUES, ("original",)),
}


def setup(p: Panel, t: int) -> Model:
    if (t - p.first) % WEEK:
        raise ValueError("Not a Monday")
    return fit(p.section(p.first, (t - p.first) // WEEK), t)


def tag(rows: list[dict]):
    """Mark the former top two per venue before wallet constraints or any subsequent fills."""
    best = set()
    for venue in sorted({r["venue"] for r in rows}):
        best.update(select(rows, (venue,), 2))
    for r in rows:
        r["legacy_top"] = (r["venue"], r["symbol"]) in best


def decide(rows: list[dict], scope: Study, key: str) -> set[tuple[str, str]]:
    """Global exposure cap in addition to the per-venue cap, including the ungated control."""
    if key not in POLICIES or not rows or len({r["stamp"] for r in rows}) != 1:
        raise ValueError("Bad model or simultaneous batch")
    seen = set()
    ranking = []
    for r in rows:
        pair = r["venue"], r["symbol"]
        if pair in seen:
            raise ValueError("Duplicate forecast")
        seen.add(pair)
        if not scope.accepts(r):
            continue
        d = r if key == "v1" else r["v2"]
        if d["eligible"] or (key == "ungated" and d["reason"] == "edge"):
            rank = finite(d["rank"])
            if rank is None:
                raise ValueError("Invalid rank")
            ranking.append((-rank, pair[1], pair[0]))
    result = set()
    held = set()
    used = Counter()
    for _, symbol, venue in sorted(ranking):
        if symbol in held or used[venue] >= scope.slots:
            continue
        held.add(symbol)
        used[venue] += 1
        result.add((venue, symbol))
        if len(result) == 8:
            break
    return result


def learn(h: History, p: Panel, rows: list[dict], decision: int, exclude: set[str]):
    """The only training label read. Never update from another venue or a held-out ticker."""
    prev = decision - 2 * WEEK
    if (
        p.venue != "binance"
        or tuple(r["symbol"] for r in rows) != p.names
        or any(
            r["venue"] != "binance" or r["stamp"] != prev or r["asof"] != prev - 1
            for r in rows
        )
    ):
        raise ValueError("Incomplete or immature historical batch")
    a = p.index(prev)
    labels = []
    for j, r in enumerate(rows):
        if r["symbol"] in exclude:
            continue
        datum = fill_sample(r, finite(p.x[a, j, 1]), finite(p.x[a + 6, j, 0]))
        if datum is not None:
            labels.append(datum)
    h.add(prev, labels)


def calibrate(
    h: History, t: int, rows: list[dict], executor: ThreadPoolExecutor | None
) -> list[dict]:
    ctx = fit_context(h, t)
    # Fill caches once on the coordinator. Worker threads read a common immutable snapshot.
    for r in rows:
        if r["p_net"] is None:
            continue
        f = profile(r)
        for k in (("risk", f.risk), *f.peers(r["symbol"])):
            ctx.lookup(k)
    work = partial(estimate, ctx)
    return list(map(work, rows) if executor is None else executor.map(work, rows))


def choices(rows: list[dict], t: int) -> dict:
    return {
        name: {
            policy: [list(pair) for pair in sorted(decide(rows, study, policy))]
            for policy in POLICIES
        }
        for name, study in STUDIES.items()
        if study.active(t)
    }


def stream(
    markets: MarketSet, models: tuple[Model, Model], workers: int, trace: list[dict]
) -> Iterator[dict]:
    ref = markets.panels["binance"]
    if models[0].first != START or models[1].first != FIRST:
        raise ValueError("Unexpected model date")
    warm = forecasts({"binance": ref}, models[0], START, ROLL_IN, workers)
    evaluation = forecasts(markets.panels, models[1], FIRST, EXTRA, workers)
    h = History()
    pending = deque()
    executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for j, (rows, batches) in enumerate(chain(warm, evaluation)):
            stamp = START + j * WEEK
            if any(r["stamp"] != stamp or r["asof"] != stamp - 1 for r in rows):
                raise ValueError("Misaligned prediction")
            trace.extend(batches)
            if len(pending) == 2:
                learn(h, ref, pending.popleft(), stamp, markets.transfer)
            tag(rows)
            pending.append([dict(r) for r in rows if r["venue"] == "binance"])
            if stamp < EARLY:
                continue
            revised = calibrate(h, stamp, rows, executor)
            for r, d in zip(rows, revised, strict=True):
                r.update(group=markets.group(r["venue"], r["symbol"]), v2=d)
            yield {"stamp": stamp, "rows": rows, "orders": choices(rows, stamp)}
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
