"""Post-hoc sensitivity to common market outages. Baseline journals stay intact.

Count a 5m interval towards a stale write-off only if at least one asset
has traded. Keep the last mark visible as stale even in a common halt.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import research_launch_data as raw
from research_launch_carry_book import POLICIES, Book, Holding
from research_launch_carry_market import SAMPLES, history
from research_launch_carry_rank import HOURS, History, Ranking, screened
from research_launch_carry_study import account
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_holdout_data import _file


class Pause(Book):
    def __init__(self, policy: str, start: int):
        super().__init__(policy, start)
        self.at_mark: dict[int, int] = {}
        self.paused = 0
        self.ignored = np.zeros(HOURS, dtype=int)

    def audit(self) -> dict:
        return {}

    def _expired(self, p: Holding, end: int):
        prefix = int(self.ignored[end - self.next - 1])
        if p.seen == end:
            self.at_mark[p.order] = prefix
        if p.order not in self.at_mark:
            raise ArithmeticError("missing initial trade")
        elapsed = end - p.seen - (prefix - self.at_mark[p.order])
        if elapsed < 0:
            raise ArithmeticError("bad stale clock")
        return elapsed >= DAY

    def step(self, r: Ranking, hour: np.ndarray, *, last: bool = False):
        # Each update to _expired reads this prefix only through its own close.
        empty = ~np.any(hour[:, :, 6] > 0, axis=1)
        self.ignored = self.paused + np.cumsum(empty)
        super().step(r, hour, last=last)
        self.paused = int(self.ignored[-1])


def check(
    key: str,
    cache: Path,
    base: Path,
    output: Path,
    recent: Path | None,
    *,
    online=False,
    variant: type[Pause] = Pause,
):
    span = SAMPLES[key]
    folder = _root(base, key)
    target = _root(output, key)
    if target.exists() and any(target.iterdir()):
        raise ValueError("fresh output required")
    doc = raw._read_json(_file(folder / "summary.json"))
    if file_hash(folder / "sources.json") != doc["sha256"]["sources.json"]:
        raise ValueError("source receipt mismatch")
    receipts = raw._read_json(_file(folder / "sources.json"))
    ledger = {}
    names, bars = history(key, cache, recent, ledger, online=online)
    state = History(names)
    before = {k: Book(k, span.start) for k in POLICIES}
    after = {k: variant(k, span.start) for k in POLICIES}
    for tick, frame in bars:
        if tick >= span.start:
            r = state.snapshot(tick)
            narrow = screened(r)
            for k in POLICIES:
                view = narrow if k == "screened" else r
                for b in (before[k], after[k]):
                    b.step(view, frame, last=tick + HOURS == span.stop)
        state.observe(tick, frame)
    if receipts != ledger:
        raise ArithmeticError("archive receipts changed")
    reports = {}
    for k, a in before.items():
        if account(a) != doc["accounts"][k]:
            raise ArithmeticError("baseline not reproduced")
        b = after[k]
        reports[k] = {
            "account": account(b),
            "unchanged": a.curve == b.curve,
            "all_missing_or_inactive": b.paused,
            "delta": b.cash - a.cash,
            **b.audit(),
        }
    target.mkdir(exist_ok=True, parents=True)
    for field in ("days", "deals", "fills", "orders"):
        rows = [r for b in after.values() for r in getattr(b, field)]
        write_rows(
            target / (field + ".csv"), rows, tuple(rows[0]) if rows else ("policy",)
        )
    _save(
        target / "pause.json",
        {
            "series": key,
            "baseline": file_hash(folder / "summary.json"),
            "reports": reports,
            "sha256": {p.name: file_hash(p) for p in sorted(target.iterdir())},
        },
    )
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=tuple(SAMPLES))
    p.add_argument("cache", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--recent", type=Path)
    p.add_argument("--online", action="store_true")
    a = p.parse_args()
    data = check(a.series, a.cache, a.results, a.output, a.recent, online=a.online)
    for k, r in data.items():
        print(
            k,
            r["unchanged"],
            r["account"]["final"],
            r["account"]["hit"],
            r["account"]["writeoffs"],
        )


if __name__ == "__main__":
    main()
