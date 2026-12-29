"""Delete later decision rows and current labels and refit all V13 prefixes.

python research_launch_causality.py ROOT
This checks a property of the estimator, not when external data was published.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_fit import checked, join, read_prediction
from research_launch_horizon import TICKS
from research_launch_horizon_model import forecast, history, window
from research_launch_model import identity
from research_launch_panel import STEP, weekfile
from research_launch_tail import write


def subset(x, c, t):
    if t not in TICKS:
        raise ValueError("unexpected clock")
    keep = x["tick"] <= t
    clean = {
        k: x[k][keep].copy()
        for k in ("tick", "asset", "features", "momentum", "background", "turnover")
    }
    marker = np.array(identity(clean))
    clean.update(week=x["week"], parent=marker, select=np.ones(int(keep.sum()), bool))
    spot = c["spot"].copy()
    spot[t // STEP + 1 :] = np.nan
    return clean, {"week": c["week"], "keys": marker, "spot": spot}


def audit(root: Path):
    folder = root / "capacity13"
    pins = json.loads((folder / "panel" / "manifest_-16_103.json").read_bytes())
    refs = json.loads((folder / "fit" / "manifest.json").read_bytes())["sha256"]
    history_cache = {}
    result = {}
    for w, rows, c in history(root):
        x = join(rows, checked(folder / "panel", w, pins))
        if w in (0, 52, 100, 102):
            full = read_prediction(folder / "fit" / weekfile(w), x, refs)
            hist = {u: history_cache[u] for u in window(w)}
            errors = []
            count = 0
            for t in TICKS:
                cut, z = subset(x, c, t)
                if not len(cut["tick"]):
                    continue
                out = forecast(w, hist, cut, z, spot_only=True)["spot"]
                ref = full[: len(out)]
                np.testing.assert_allclose(out, ref, atol=1e-10, rtol=0)
                errors.append(float(np.abs(out - ref).max()))
                count += out.size
            result[str(w)] = {
                "rows": len(full),
                "windows": len(errors),
                "comparisons_with_repeated_prefixes": count,
                "max_error": max(errors),
                "first_training_week": min(hist),
                "last_training_week": max(hist),
            }
            print("checked", w, result[str(w)], flush=True)
        history_cache[w] = (x, {k: c[k] for k in ("spot", "keys", "week")})
        history_cache.pop(w - 27, None)
    write(folder / "prefix.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
