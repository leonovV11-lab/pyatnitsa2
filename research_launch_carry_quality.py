"""Post-replay assessment of cross-sectional rankings, with right censoring.

The label is the price return at the next 24h boundary. It is neither an
executed trade nor a profit estimate. Scores have no probability units.
"""

from __future__ import annotations

import math

import numpy as np

from research_launch_carry_rank import HOURS, Ranking
from research_launch_day_book import stamp
from research_launch_day_source import DAY


def _tied(x):
    _, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - 0.5 * counts)[idx] - 0.5 * len(x)


def spearman(a, b):
    """Average ranks for ties. A constant series has no rank correlation."""
    if len(a) < 2:
        return None
    x, y = _tied(a), _tied(b)
    scale = math.sqrt(float((x @ x) * (y @ y)))
    return float((x @ y) / scale) if scale > 0 else None


def _hour(obs, score, ranks):
    finite = np.isfinite(obs)
    selected = ranks > 0
    included = finite & selected
    rest = finite & ~selected
    a = obs[included]
    b = obs[rest]
    return {
        "n": int(selected.sum()),
        "win": int((a > 0).sum()),
        "valid": len(a),
        "others": len(b),
        "mean": float(a.mean()) if len(a) else None,
        "other": float(b.mean()) if len(b) else None,
        "delta": float(a.mean() - b.mean()) if len(a) and len(b) else None,
        "rho": spearman(score[finite], obs[finite]),
    }


class Tape:
    def __init__(self, start: int, names: tuple[str, ...]):
        self.names = names
        self.start = start
        self.sections: list[dict] = []
        self.closes: list[np.ndarray] = []
        self.points: list[dict] = []

    def add(self, r: Ranking, clean: Ranking):
        if (
            r.tick != self.start + len(self.points) * HOURS
            or r.names != self.names
            or r.tick != clean.tick
            or clean.names != self.names
        ):
            raise ValueError("decision clock or universe mismatch")

        def ranks(idx):
            z = np.zeros(len(r.names), dtype=np.int8)
            z[idx] = np.arange(1, len(idx) + 1)
            return z[r.index]

        ids = r.index
        mask = np.zeros(len(r.names), dtype=bool)
        mask[clean.index] = True
        self.sections.append(
            {
                "tick": np.full(len(ids), r.tick, np.int64),
                "asset": ids.astype(np.int32),
                "price": r.price[ids],
                "week": r.week[ids],
                "month": r.month[ids],
                "vol": r.vol[ids],
                "score": r.score[ids],
                "rank": ranks(r.targets),
                "hour": r.hour[ids],
                "day": r.day[ids],
                "included": mask[ids],
                "clean_rank": ranks(clean.targets),
                "liquid_rank": ranks(r.liquid),
            }
        )
        self.points.append(
            {
                "tick": r.tick,
                "msk": stamp(r.tick),
                "eligible": len(ids),
                "btc": r.btc if np.isfinite(r.btc) else None,
                "breadth": r.breadth,
                "gate": int(r.open),
                "clean_gate": int(clean.open),
                "clean_breadth": clean.breadth,
                "clean_eligible": len(clean.index),
            }
        )
        self.closes.append(r.price.copy())

    def seal(self, end: np.ndarray):
        """Only here, after the last decision, are later closes available."""
        if not self.sections or end.shape != (len(self.names),):
            raise ValueError("incomplete close grid")
        n = len(self.points)
        lookup = [*self.closes, end]
        hours = []
        for i, (record, z) in enumerate(zip(self.points, self.sections, strict=True)):
            valid = i + 24 <= n
            future = (
                lookup[i + 24][z["asset"]]
                if valid
                else np.full(len(z["asset"]), np.nan)
            )
            obs = future / z["price"] - 1
            if (obs <= -1).any() or np.isinf(obs).any():
                raise ValueError("bad future quote")
            z["ret24"] = obs
            f = z["included"]
            primary = _hour(obs, z["score"], z["rank"])
            narrow = _hour(obs[f], z["score"][f], z["clean_rank"][f])
            hours.append(
                {
                    **record,
                    "right_edge": int(not valid),
                    "known": int(np.isfinite(obs).sum()),
                    **primary,
                    **{"clean_" + k: v for k, v in narrow.items()},
                }
            )
        rows = {
            k: np.concatenate([z[k] for z in self.sections]) for k in self.sections[0]
        }
        rows["names"] = np.array(self.names, dtype=str)
        return rows, hours


def _group(hours, prefix):
    def values(k):
        return [r[prefix + k] for r in hours if r[prefix + k] is not None]

    def average(x):
        return math.fsum(x) / len(x) if x else None

    count = sum(values("n"))
    valid = sum(values("valid"))
    edge = sum(r[prefix + "n"] for r in hours if r["right_edge"])
    paired = [r for r in hours if r[prefix + "delta"] is not None]
    diffs = values("delta")
    return {
        "hours": len(hours),
        "ideas": count,
        "valid": valid,
        "missing": count - valid,
        "right_edge": edge,
        "market_gap": count - valid - edge,
        "up": sum(values("win")) / valid if valid else None,
        "paired": len(paired),
        "better": sum(v > 0 for v in diffs),
        "leader_mean": average([r[prefix + "mean"] for r in paired]),
        "rest_mean": average([r[prefix + "other"] for r in paired]),
        "delta": average(diffs),
        "rho": average(values("rho")),
    }


def compare(hours):
    midnight = [r for r in hours if r["tick"] % DAY == DAY - 36]
    return {
        "hours": len(hours),
        "forecasts": sum(r["eligible"] for r in hours),
        "labels": sum(r["known"] for r in hours),
        "censored": sum(r["eligible"] for r in hours if r["right_edge"]),
        "missing_close": sum(
            r["eligible"] - r["known"] for r in hours if not r["right_edge"]
        ),
        "gate": sum(r["gate"] for r in hours),
        "universe": [
            min(r["eligible"] for r in hours),
            float(np.median([r["eligible"] for r in hours])),
            max(r["eligible"] for r in hours),
        ],
        "leaders": _group(hours, ""),
        "midnight": _group(midnight, ""),
        "screened": _group(hours, "clean_"),
        "clean_midnight": _group(midnight, "clean_"),
    }
