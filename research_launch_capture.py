"""Historical V17 outcomes. Reconstruct old execution before computing any new label.

python research_launch_capture.py ROOT --series standard
python research_launch_capture.py ROOT --series H
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity import prepare
from research_launch_capacity_fit import join
from research_launch_clock import CLOCK, check_prices, read, store, where
from research_launch_horizon import slices
from research_launch_horizon_model import digest
from research_launch_panel import WEEK, read_npz, safe_npz, weekfile
from research_launch_paths import TAKE
from research_launch_selection_history import HISTORY, HOURS, price_marks, source
from research_launch_tail import write
from research_launch_transfer import interval, sample, verified_marks

SPANS = {"standard": ((52, 100), (100, 103)), "H": ((-105, -93),)}
TRAIN = {"standard": range(25, 103), "H": HISTORY}
REPLACED = ("sale_price", "sale_cap", "last_close", "net", "unfilled", "why", "due")


def checked_pair(prior, restored, alt):
    if set(prior) != set(restored) or set(restored) != set(alt):
        raise ValueError("unexpected outcome fields")
    change = alt["why"] == TAKE
    if np.any(alt["due"] > prior["due"]) or np.any(change & (prior["entry_cap"] <= 0)):
        raise ValueError(
            "new target cannot delay the initial sale or precede the purchase"
        )
    for k, a in prior.items():
        b = restored[k]
        if k in ("keys", "week"):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a, alt[k])
            continue
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        mask = ~change if k in REPLACED else np.ones_like(change)
        np.testing.assert_allclose(b[mask], alt[k][mask], rtol=1e-12, atol=1e-12)
    return int(change.sum())


def manifest(root, series):
    if series == "standard":
        return root / "clock15" / "panel" / "standard.json"
    if series == "H":
        return root / "selection16" / "archive" / "manifest.json"
    raise ValueError("unknown capture history")


def tapes(root, series, first):
    if series == "standard":
        yield from slices(root, first, TRAIN[series].stop)
        return
    from research_launch_holdout_data import Archive

    archive = Archive(root, series="H")
    for a in range(first, HISTORY.stop, 3):
        n = min(3, HISTORY.stop - a)
        names, ids, block = interval(archive, a, n)
        for j in range(n):
            yield a + j, names, ids, block[j * WEEK : (j + 2) * WEEK]
        del block


def original(root, series, w, previous, new):
    if w not in TRAIN[series]:
        raise ValueError("outside declared history")
    name = weekfile(w)
    if series == "standard":
        return read(root / "clock15" / "panel", w, previous[name])
    if w in HOURS:
        return source(root / "selection16" / "archive", w, previous[name], "dense")
    return read(root / "capture17" / "warmup", w, new["warmup"])


def loaded(root, series, w, previous, receipt):
    name = weekfile(w)
    pin = receipt[name]
    file = root / "capture17" / "panel" / name
    if pin["week"] != w or digest(file) != pin["sha256"]:
        raise ValueError("changed capture outcomes")
    x, d, c = original(root, series, w, previous, pin)
    revised = {**d, **read_npz(file)}
    if (
        len(d["net"]) != pin["n"]
        or int(revised["week"]) != w
        or np.count_nonzero(revised["why"] == TAKE) != pin["changed"]
    ):
        raise ValueError("misaligned outcome rows")
    rows = join(x, d)
    # Capture may only change labels. All predictors are shared with V15.
    if str(d["keys"].item()) != str(revised["keys"].item()) or np.any(
        ~np.isfinite(revised["net"])
    ):
        raise ValueError("mismatched revised outcomes")
    return rows, d, c, revised


def build(root: Path, series):
    file = manifest(root, series)
    base = json.loads(file.read_bytes())
    anchor = digest(file)
    dest = root / "capture17"
    proofs = dest / "proof"
    proofs.mkdir(exist_ok=True, parents=True)
    inventory = {}
    span = TRAIN[series]
    first = span.start
    for w in span:
        name = weekfile(w)
        record = proofs / Path(name).with_suffix(".json")
        if not record.is_file():
            break
        pin = json.loads(record.read_bytes())
        if pin["source"] != anchor:
            raise ValueError("changed source manifest")
        inventory[name] = pin
        loaded(root, series, w, base, inventory)
        first = w + 1
    if first == span.stop:
        print("already prepared", series, first, flush=True)
    feed = tapes(root, series, first) if first < span.stop else ()
    for w, names, ids, bars in feed:
        name = weekfile(w)
        pin = {"week": w, "source": anchor}
        if series == "H" and w not in HOURS:
            ref = source(file.parent, w, base[name], "midnight")
            extra = sample(w, names, ids, bars, clock=CLOCK)
            pin["warmup"] = store(dest / "warmup", w, extra, ref)
            del extra
        else:
            marks = (
                price_marks(file.parent, w, base[name])
                if series == "H"
                else verified_marks(where(root, w), w)
            )
            check_prices(ids, bars[WEEK:, :, 3], marks)
        x, prior, _ = original(root, series, w, base, pin)
        np.testing.assert_array_equal(x["names"], names)
        restored = prepare(x, ids, bars, clock=CLOCK)
        alt = prepare(x, ids, bars, clock=CLOCK, capture=True)
        changed = checked_pair(prior, restored, alt)
        target = dest / "panel" / name
        safe_npz(target, **{k: alt[k] for k in (*REPLACED, "keys", "week")})
        pin.update(n=len(prior["net"]), changed=changed, sha256=digest(target))
        inventory[name] = pin
        loaded(root, series, w, base, inventory)
        write(proofs / Path(name).with_suffix(".json"), pin)
        print("captured", w, changed, "of", pin["n"], flush=True)
        del bars
    if set(inventory) != {weekfile(w) for w in span} or digest(file) != anchor:
        raise ValueError("incomplete study or changed anchor")
    write(dest / "panel" / (series + ".json"), inventory)


def reader(root, series):
    file = manifest(root, series)
    obj = root / "capture17" / "panel" / (series + ".json")
    base = json.loads(file.read_bytes())
    anchor = digest(file)
    inventory = json.loads(obj.read_bytes())
    if set(inventory) != {weekfile(w) for w in TRAIN[series]} or any(
        pin["source"] != anchor for pin in inventory.values()
    ):
        raise ValueError("invalid capture calendar or source")
    return lambda w: loaded(root, series, w, base, inventory), digest(obj)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=tuple(SPANS), required=True)
    args = cli.parse_args()
    build(args.root, args.series)
