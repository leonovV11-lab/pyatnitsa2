"""Candidate spot rules from complete Moscow days, aligned flow and positioning snapshots."""
from dataclasses import dataclass, replace

import numpy as np

from research_spot_portfolio import (
    BUY_QUOTE,
    CLOSE,
    DAY,
    HIGH,
    QUOTE,
    VOLUME,
    Decision,
    Rule,
    Tape,
)
from research_spot_sources import Extra

HISTORY = 85
BASELINES = ("cash", "btc", "liquid", "anchor")
BROAD = ("channel", "durable", "calm", "pullback", "debut", "leader", "blend")
SPECIAL = ("spot", "spread", "washout", "position", "contrarian", "confirm")
CANDIDATES = BROAD + SPECIAL
RULES = {
    "cash": Rule(1), "btc": Rule(1), "liquid": Rule(5), "anchor": Rule(1),
    "channel": Rule(4), "durable": Rule(3), "calm": Rule(3), "leader": Rule(1),
    "pullback": Rule(4, 14, 3), "debut": Rule(4, 21, once=True), "blend": Rule(4),
    "spot": Rule(2, 14, 2), "spread": Rule(2, 14, 2), "washout": Rule(2, 14, 2),
    "position": Rule(2, 14, 2), "contrarian": Rule(2, 14, 2), "confirm": Rule(2, 14, 2),
    "core_price": Rule(2, 14, 2), "trio_price": Rule(2, 14, 2),
}
DAILY_FLOW = ("same_clock", "rolling_pool", "breadth_pool")
for _name in DAILY_FLOW:
    RULES[_name] = Rule(2, 14, 2)
SIZED = {f"{model}_{variant}": model
         for model in ("spot", "position", *DAILY_FLOW, "core_price") for variant in ("reserve", "scale")}
for _key, _model in SIZED.items():
    RULES[_key] = replace(RULES[_model], sizing=_key.rsplit("_", 1)[1])
REVISED = DAILY_FLOW + tuple(k for k, v in SIZED.items() if v != "core_price")


def ranked(ids: np.ndarray, scores: np.ndarray, mask: np.ndarray, top: int = 40) -> tuple[int, ...]:
    valid = np.flatnonzero(mask & np.isfinite(scores))
    order = np.lexsort((ids[valid], -scores[valid]))
    return tuple(map(int, ids[valid[order[:top]]]))


def members(ids: np.ndarray, mask: np.ndarray) -> tuple[int, ...]:
    return tuple(map(int, ids[mask]))


def spread_risk(ids: tuple[int, ...], returns: np.ndarray) -> tuple[int, ...]:
    """Greedily drop highly correlated near-duplicates using only past returns."""
    if len(ids) < 2:
        return ids
    matrix = returns[:, ids]
    centered = matrix - matrix.mean(axis=0)
    scale = np.linalg.norm(centered, axis=0)
    z = centered / np.maximum(scale, 1e-12)
    keep: list[int] = []
    for j in range(len(ids)):
        if scale[j] > 1e-12 and all(z[:, j] @ z[:, k] < .80 for k in keep):
            keep.append(j)
    return tuple(ids[j] for j in keep)


@dataclass
class Screen:
    bars: np.ndarray
    age: np.ndarray
    btc: int

    def __post_init__(self):
        if self.bars.shape[1] != HISTORY:
            raise ValueError("Expected 85 completed days")
        self.c = self.bars[CLOSE]
        self.ids = np.arange(self.c.shape[1])
        self.last = self.c[-1]
        q = self.bars[QUOTE]
        self.complete = np.all(np.isfinite(self.c), axis=0)
        self.volume = q[-28:].sum(axis=0)
        self.liquid = self.complete & (np.median(q[-28:], axis=0) >= 2e6) & (q[-1] >= 250_000)
        top = ranked(self.ids, self.volume, self.liquid)
        self.large = np.zeros(len(self.last), dtype=bool)
        self.large[list(top)] = True
        self.r1 = self.last/self.c[-2]-1
        self.r7 = self.last/self.c[-8]-1
        self.r28 = self.last/self.c[-29]-1
        self.r84 = self.last/self.c[-85]-1
        self.ma28 = self.c[-28:].mean(axis=0)
        self.ma84 = self.c[-84:].mean(axis=0)
        self.low20 = self.c[-21:-1].min(axis=0)
        self.returns = np.diff(np.log(self.c), axis=0)
        self.downside = np.maximum(.01, np.sqrt(np.mean(np.minimum(self.returns, 0)**2, axis=0)))
        self.up = bool(self.complete[self.btc] and self.last[self.btc] > self.ma84[self.btc])

    def debut(self) -> Decision:
        q = self.bars[QUOTE]
        value = q[-14:].sum(axis=0) / self.bars[VOLUME, -14:].sum(axis=0)
        valid = (self.age >= 14) & (self.age <= 60) & (np.median(q[-14:], axis=0) >= 2e6)
        clear = (self.r7 > 0) & (self.r1 > 0) & (self.last > value) & (q[-1] >= 250_000)
        return Decision(ranked(self.ids, self.last/value, valid & clear),
                        members(self.ids, self.last > self.c[-8:-1].min(axis=0)))

    def fast(self) -> dict[str, Decision]:
        prior = self.bars[HIGH, -56:-1].max(axis=0)
        channel = self.large & (self.last > prior)
        keep = self.liquid & (self.last > self.low20)
        # Relative drop up to yesterday, followed by a confirmed positive close.
        previous_week = self.c[-2]/self.c[-9]
        gap = previous_week/previous_week[self.btc] - 1
        rebound = self.large & self.up & (self.r28 > 0) & (gap < -.05) & (self.r1 > 0)
        inside = keep & (self.last < self.c[-21:-1].max(axis=0))
        return {
            "channel": Decision(ranked(self.ids, self.last/prior, channel), members(self.ids, keep)),
            "pullback": Decision(ranked(self.ids, -gap, rebound), members(self.ids, inside)),
            "debut": self.debut(),
        }

    def slow(self) -> dict[str, Decision]:
        anchor = (self.btc,) if self.up else ()
        positive = self.large & self.up & (self.r84 > 0) & (self.r28 > 0)
        slope = (np.log1p(self.r84) + np.log1p(self.r28)) / self.downside
        quality = ranked(self.ids, slope, positive)
        low_risk = ranked(self.ids, -self.downside, positive)
        diversified = spread_risk(low_risk[:12], self.returns[-56:])
        leader = ranked(self.ids, self.r84, self.large & (self.r84 > 0) & (self.last > self.ma84))
        wide = np.count_nonzero(self.large & (self.r28 > 0)) * 2 > self.large.sum()
        votes = ((self.last > self.ma84).astype(int) + int(wide)
                 + (self.last > self.c[-29:-1].max(axis=0)).astype(int))
        consensus = ranked(self.ids, slope, self.large & (votes == 3))
        return {
            "anchor": Decision(anchor, anchor),
            "durable": Decision(quality[:3], quality[:9]),
            "calm": Decision(diversified[:3], diversified[:6]),
            "leader": Decision(leader[:1], leader[:3]),
            "blend": Decision(consensus[:4], members(self.ids, self.liquid & (votes >= 2))),
        }

    def daily_flow(self, extra: Extra) -> dict[str, Decision]:
        q = self.bars[QUOTE]
        buys = self.bars[BUY_QUOTE]
        delta = (buys[-3:].sum(axis=0)/q[-3:].sum(axis=0)
                 - buys[-31:-3].sum(axis=0)/q[-31:-3].sum(axis=0))
        positive = self.liquid & (self.r1 > 0) & (self.last > self.ma28) & (delta > 0)
        keep = self.liquid & (self.last > self.low20)
        pool = np.asarray(ranked(self.ids, self.volume, self.liquid, 12), dtype=int)
        core = np.asarray(extra.liquid)
        rotating = ranked(pool, delta[pool], positive[pool])
        wide = np.count_nonzero(self.large & (self.last > self.ma28)) * 2 > self.large.sum()
        # Positions can stay on the book even if the top-12 list changes.
        outside = members(self.ids, keep)
        return {
            "same_clock": Decision(ranked(core, delta[core], positive[core]), members(core, keep[core])),
            "rolling_pool": Decision(rotating, outside),
            "breadth_pool": Decision(rotating if self.up and wide else (), outside),
        }

    def derivatives(self, extra: Extra, day: int) -> dict[str, Decision]:
        # Futures are observations only. Every simulated fill remains a spot purchase or sale.
        liquid = np.asarray(extra.liquid)
        trio = np.asarray(extra.trio)
        momentum = (self.r1 > 0) & (self.last > self.ma28) & self.liquid
        allow = momentum[liquid]
        recovery = (self.r1[liquid] > 0) & (self.r7[liquid] < 0) & self.liquid[liquid]
        keep = self.liquid & (self.last > self.low20)
        held = members(liquid, keep[liquid])
        small = members(trio, keep[trio])
        spot, perp = extra.spot[day], extra.perp[day]
        gap = spot-perp
        divergence = (spot > 0) & (gap > 0)
        tilt, accounts, oi = extra.crowd[day].T
        difference = tilt-accounts
        positions = (difference > 0) & (oi > 0)
        return {
            "core_price": Decision(ranked(liquid, self.r7[liquid], allow), held),
            "trio_price": Decision(ranked(trio, self.r7[trio], momentum[trio]), small),
            "spot": Decision(ranked(liquid, spot, allow & (spot > 0)), held),
            "spread": Decision(ranked(liquid, gap, allow & divergence), held),
            "washout": Decision(ranked(liquid, gap, recovery & divergence & (perp < 0)), held),
            "position": Decision(ranked(trio, difference, momentum[trio] & positions), small),
            "contrarian": Decision(ranked(trio, -accounts, momentum[trio] & (accounts < 0)), small),
            "confirm": Decision(ranked(liquid, gap, allow & divergence & positions[0]), held),
        }


def decisions(tape: Tape, first: int, end: int, extra: Extra | None = None) -> dict[str, dict[int, Decision]]:
    """One pass over daily slices. Each independent period begins on a Monday with clean cash."""
    start, stop = tape.index(first), tape.index(end)
    if start < HISTORY or start >= stop or (first+10800-4*DAY) % (7*DAY) or (stop-start) % 7:
        raise ValueError("Need a Monday after warmup and complete weeks")
    btc = tape.symbols.index("BTCUSDT")
    schedules: dict[str, dict[int, Decision]] = {k: {} for k in RULES}
    age = np.isfinite(tape.bars[CLOSE, :start]).sum(axis=0)
    # First observed trading day, independent of any later relisting.
    first_seen = np.where(age > 0, np.argmax(np.isfinite(tape.bars[CLOSE, :start]), axis=0), start)
    for i in range(start, stop):
        absent = (first_seen == i-1) & ~np.isfinite(tape.bars[CLOSE, i-1])
        first_seen[absent] = i
        frame = Screen(tape.bars[:, i-HISTORY:i], i-first_seen, btc)
        if i == start:
            schedules["btc"][i] = Decision((btc,), ())
            schedules["liquid"][i] = Decision(ranked(frame.ids, frame.volume, frame.liquid, 5), ())
        daily = frame.fast()
        if (i-start) % 7 == 0:
            daily.update(frame.slow())
        if extra is not None:
            daily.update(frame.derivatives(extra, i))
            daily.update(frame.daily_flow(extra))
        for name, row in daily.items():
            schedules[name][i] = row
    if extra is None:
        return {k: schedules[k] for k in BASELINES + BROAD}
    for name, parent in SIZED.items():
        schedules[name] = schedules[parent]
    return schedules
