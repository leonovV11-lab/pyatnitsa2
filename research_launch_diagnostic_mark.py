"""Sensitivity of V28 to terminal write-offs and selection of large winners.

Residuals are marked only after all original decisions. The bids, actual
sale proceeds and next-day cash at this mark are unknown. The shadow values
must never be used to fund a purchase or revise the original accounts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash, write_rows
from research_launch_diagnostic_study import daily, group_times, read
from research_launch_universe_cash import ANNUAL, EVENT, UNIT
from research_launch_universe_data import read_json, read_seal
from research_launch_universe_features import DAY, HOUR, START

TERMS = {**ANNUAL, **EVENT}


def ledger(t, names, x, state, pnl):
    index = {k: i for i, k in enumerate(names)}
    ages = defaultdict(list)
    marked = defaultdict(float)
    for (symbol, k), (amount, buy) in state.items():
        market = x[:, index[symbol]]
        times = np.flatnonzero(market[:, 4] > 0)
        require(len(times) and buy <= times[-1] + 1, "no active mark since purchase")
        age = int(DAY - times[-1] - 1)
        ages[k].append(age)
        c = TERMS[k]
        marked[k] += amount * float(market[times[-1], 3]) * (1 - c.impact) * (1 - c.fee)
    return [
        {
            "date": stamp(t)[:10],
            "policy": k,
            "net": p,
            "writeoffs": len(ages[k]),
            "age": max(ages[k], default=0),
            "mark": marked[k],
            "estimate": p + marked[k],
            "hit": int(p + marked[k] >= 50),
        }
        for k, p in pnl.items()
    ]


def signal_days(t, names, x, alerts):
    # Per symbol and UTC day, use the first alert, including pairs which
    # never crossed the threshold and pairs that had already crossed it.
    records = []
    for i, tick in sorted(alerts.items()):
        a = x[:, i]
        traded = a[:, 4] > 0
        if not traded.any() or not np.isfinite(a).all():
            continue
        first = int(traded.argmax())
        base = float(a[first, 0])
        crossed = np.flatnonzero(traded & (a[:, 3] >= 1.4 * base))
        end = int(t + 1 + crossed[0]) if len(crossed) else -1
        before = end > tick
        ch = float(a[tick - t - 1, 3] / base - 1) if tick > t + first else None
        records.append(
            {
                "utc_tick": t,
                "symbol": names[i],
                "tick": tick,
                "base": base,
                "change": ch,
                "crossing": end,
                "already": int(0 <= end <= tick),
                "before": int(before),
                "minutes": int((end - tick) * 5) if before else -1,
            }
        )
    return records


def sources(p, idx):
    paid = {}
    state = defaultdict(dict)
    for r in read(p / "fills.csv"):
        key = (r["date"], r["policy"], r["order"])
        if r["side"] == "buy":
            paid[key] = int(r["tick"])
        if r["side"] == "writeoff":
            end = int(r["tick"])
            k = (r["symbol"], r["policy"])
            require(
                k not in state[r["date"]] and (end - START) % DAY == 0,
                "unexpected writeoff",
            )
            state[r["date"]][k] = (int(r["steps"]) / UNIT, paid[key] - end + DAY)
    pnl = defaultdict(dict)
    for r in read(p / "days.csv"):
        pnl[r["date"]][r["policy"]] = float(r["end"]) - float(r["start"])
    times = group_times(
        (int(r["tick"]), idx[r["symbol"]]) for r in read(p / "isolated.csv")
    )
    return state, pnl, times


def run(p: Path, pin: str, data: Path, dest: Path):
    doc = read_json(_root(p, "summary.json"), pin)
    require(
        doc["study"] == "independent_days" and doc["days"] == 365, "wrong diagnostic"
    )
    for name in ("fills.csv", "days.csv", "isolated.csv"):
        require(file_hash(_root(p, name)) == doc["sha256"][name], "wrong input")
    m = read_seal(data, doc["previous_sha256"]["data"])
    names = tuple(m["active"])
    state, pnl, alerts = sources(p, {k: i for i, k in enumerate(names)})
    accounts = []
    events = []
    previous = None
    pivot = 3 * HOUR
    for t, x in daily(data, m):
        key = stamp(t)[:10]
        accounts.extend(ledger(t, names, x, state[key], pnl[key]))
        if previous is not None:
            utc = t + pivot - DAY
            full = np.concatenate((previous, x[:pivot]), axis=0)
            events.extend(signal_days(utc, names, full, alerts[utc]))
        previous = x[pivot:].copy()
        del x
    require(
        sum(e["before"] for e in events) == doc["moves"]["40"]["alert"],
        "first alert mismatch",
    )
    out = _root(dest.parent, dest.name)
    out.mkdir(exist_ok=True, parents=True)
    write_rows(out / "residuals.csv", accounts)
    write_rows(out / "signal_days.csv", events)
    result = {
        "previous_sha256": pin,
        "accounts": {},
        "events": len(events),
        "already": sum(e["already"] for e in events),
        "before": sum(e["before"] for e in events),
        "sha256": {k: file_hash(out / k) for k in ("residuals.csv", "signal_days.csv")},
    }
    for k, q in doc["accounts"].items():
        c = [a for a in accounts if a["policy"] == k]
        total = sum(a["writeoffs"] for a in c)
        require(
            len(c) == 365
            and total == q["writeoffs"]
            and abs(sum(a["net"] for a in c) - q["net"]) < 1e-6,
            "cash mismatch",
        )
        result["accounts"][k] = {
            "writeoffs": total,
            "total_mark": sum(a["mark"] for a in c),
            "mean": sum(a["estimate"] for a in c) / 365000,
            "hit": sum(a["hit"] for a in c),
            "max_age_min": 5 * max(a["age"] for a in c),
            "affected": sum(a["writeoffs"] > 0 for a in c),
        }
    _save(out / "summary.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("diagnostic", type=Path)
    p.add_argument("pin")
    p.add_argument("data", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    print(run(a.diagnostic, a.pin, a.data, a.dest))


if __name__ == "__main__":
    main()
