"""Paired paper decisions, including vetoes, latency and explicit review costs.

CLI reads one local JSON object containing frozen_at, start, end, as_of and
rows. Each row includes the identity and observed_at of the original
opportunity, decision_at, expires_at, executed_at or null, intent (take or
skip), available_at, marked_net_usdt after execution costs at the *actual*
modelled time of the decision, separate review_cost_usdt and provenance.
Do not supply account data. A result describes only the supplied tape.
See tests/test_review_value.py for the complete synthetic schema.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from market_evidence import compare_prospective_policies

EXPERIMENTS = ("early", "arena", "team")


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("not a finite number")
    return float(x)


def compare_methods(rows, *, frozen_at, start, end, as_of):
    if not 0 <= _number(frozen_at) < _number(start) < _number(end) <= _number(as_of):
        raise ValueError("clock order")
    buckets: dict[str, dict] = {method: {} for method in ("technical", *EXPERIMENTS)}
    for x in rows:
        method = x["method"]
        symbol = x["symbol"]
        if (
            method not in buckets
            or x["provenance"] not in ("paper_journal", "paper_replay")
            or not all(
                isinstance(v, str) and v.strip()
                for v in (x["venue"], x["event_id"], symbol, x["family"], x["revision"])
            )
        ):
            raise ValueError("unrecognised method or identity")
        if method == "team" and (type(x.get("roles")) is not int or x["roles"] != 50):
            raise ValueError("incomplete role review")
        seen, decided, expires, known, pnl, fee = (
            _number(x[k])
            for k in (
                "observed_at",
                "decision_at",
                "expires_at",
                "available_at",
                "marked_net_usdt",
                "review_cost_usdt",
            )
        )
        if (
            not start <= seen < end
            or not seen <= decided <= known
            or seen >= expires
            or fee < 0
        ):
            raise ValueError("opportunity outside the frozen evaluation")
        if x["intent"] == "take":
            executed = _number(x["executed_at"])
            if not decided <= executed < expires or executed > known:
                raise ValueError("stale or impossible execution")
        elif x["intent"] != "skip" or x["executed_at"] is not None or pnl != 0:
            raise ValueError("supply a zero mark for abstention")
        key = (x["event_id"], x["venue"], symbol, x["family"], x["revision"])
        if key in buckets[method]:
            raise ValueError("duplicate decision")
        buckets[method][key] = {
            **x,
            "family": json.dumps([x["family"], symbol]),
            "net_pnl_usdt": pnl - fee,
        }
    base = buckets["technical"]
    result = {}
    for name in EXPERIMENTS:
        group = buckets[name]
        if any(
            group[k]["expires_at"] != base[k]["expires_at"]
            for k in base.keys() & group.keys()
        ):
            raise ValueError("different expiry on a matched opportunity")
        record = compare_prospective_policies(
            list(base.values()),
            list(group.values()),
            frozen_at=frozen_at,
            start=start,
            end=end,
            as_of=as_of,
        )
        if record["status"] == "complete":
            record["expired"] = sum(
                v["decision_at"] >= v["expires_at"] for v in group.values()
            )
            record["review_cost_usdt"] = math.fsum(
                v["review_cost_usdt"] for v in group.values()
            )
            record["extra_latency_s"] = fmean(
                group[k]["decision_at"] - v["decision_at"] for k, v in base.items()
            )
        result[name] = record
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paper_tape", type=Path)
    doc = json.loads(cli.parse_args().paper_tape.read_text(encoding="utf-8"))
    print(json.dumps(compare_methods(**doc), allow_nan=False, indent=2))
