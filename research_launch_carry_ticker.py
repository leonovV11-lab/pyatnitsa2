"""Historical sensitivity for the documented BCHABC to BCH 1:1 credit.

Run separately on Z. This moves an existing holding at the snapshot, never
the pre-event signal history. Output goes to a fresh directory. Account
entries before the snapshot use the old name and exits the new name.
Cross-check the action log by (policy, order). No generic ticker matching.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research_launch_carry_pause import Pause, check
from research_launch_carry_rank import HOURS, Ranking
from research_launch_day_book import stamp
from research_launch_day_source import origin

ANNOUNCEMENT = "https://www.binance.com/en-IN/support/announcement/detail/360037219511"
OLD, NEW = "BCHABCUSDT", "BCHUSDT"
# UTC 02:00 suspension, 04:00 snapshot, 10:00 trading. origin is Moscow.
SUSPEND = origin("2019-11-28") + 5 * HOURS
SNAPSHOT = SUSPEND + 2 * HOURS
RESUME = SUSPEND + 8 * HOURS


class Ticker(Pause):
    def __init__(self, policy: str, start: int):
        super().__init__(policy, start)
        self.actions: list[dict] = []

    def audit(self):
        return {"actions": self.actions, "announcement": ANNOUNCEMENT}

    def _plan(self, r: Ranking, last: bool):
        if r.tick == SNAPSHOT:
            i, j = r.names.index(OLD), r.names.index(NEW)
            if i in self.held:
                if j in self.held or self.actions:
                    raise ValueError("ambiguous successor balance")
                holding = self.held.pop(i)
                self.held[j] = holding
                self.actions.append(
                    {
                        "policy": self.policy,
                        "order": holding.order,
                        "msk": stamp(r.tick),
                        "from": OLD,
                        "to": NEW,
                        "ratio": 1,
                        "lots": holding.remain,
                        "unit_cost": holding.unit_cost,
                        "last_mark": holding.mark,
                        "last_seen": stamp(holding.seen),
                    }
                )
        return super()._plan(r, last)

    def step(self, r: Ranking, hour: np.ndarray, *, last: bool = False):
        if SUSPEND <= r.tick < RESUME:
            cols = [r.names.index(OLD), r.names.index(NEW)]
            if np.any(hour[:, cols, 6] > 0):
                raise ValueError("archive contradicts announced suspension")
        super().step(r, hour, last=last)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = check("Z", a.cache, a.results, a.output, None, variant=Ticker)
    for k, r in data.items():
        print(
            k, r["unchanged"], r["account"]["final"], r["account"]["hit"], r["actions"]
        )


if __name__ == "__main__":
    main()
