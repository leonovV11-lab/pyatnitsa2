"""Sensitivity to delisted OKX assets, distinct from the registered samples.

Only the separate marked experiment carries the last observed trade across
intervals with no trades in the source archive. It never creates liquidity.
The first and last instants are checked against the archived trade data and
the fixed instrument catalogue. No backfilling before the first observation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research_launch_adaptive_data import calendar, history
from research_launch_adaptive_features import LOOKBACK, STEP
from research_launch_adaptive_fit import TRAIN
from research_launch_adaptive_study import run
from research_launch_adaptive_trades import restore
from research_launch_day_input import _root, _save
from research_launch_okx_fills import HORIZON, Grid
from research_launch_okx_model import HOUR, LENGTH, PAST
from research_launch_okx_source import TICK_MS, instruments
from research_launch_okx_study import replay

PINS = {
    "NAVX": "51b4981d073bb0025758b83aabd00702385975e649c33afb0d9476a2cac4e7d0",
    "RVN": "0bfb73f6f11eb0cd80a15b06e29945e52dfe37deaf5c40ee249d700c70e63c6f",
    "SD": "0b3cd2c6a1cab379e0f1c7c047de8061e4b4b8c9dc00987940c863153c4b9651",
    "ZKJ": "e5ddaf2e3a10080c0e63c844ed8acc39d2b261c45200d9f480154d5f05f1c6d3",
}
FIRST = 5966448
EXPIRY = 5990784


def vintage(raw: np.ndarray):
    if raw.ndim != 2 or raw.shape[1] != 7:
        raise ValueError("bad tape dimensions")
    missing = np.isnan(raw).all(1)
    if not np.isfinite(raw[~missing]).all() or (raw[~missing, 6] != 1).any():
        raise ValueError("ambiguous missing interval")
    index = np.maximum.accumulate(np.where(missing, -1, np.arange(len(raw))))
    result = raw.copy()
    use = missing & (index >= 0)
    result[use, :4] = raw[index[use], 3, None]
    result[use, 4:] = 0
    return result


def merge(
    names: tuple[str, ...], base: np.ndarray, add: dict[str, np.ndarray], offset: int
):
    if (
        offset < 0
        or set(names) & set(add)
        or names != tuple(sorted(set(names)))
        or base.shape != (len(base), len(names), 7)
    ):
        raise ValueError("incompatible universe or dates")
    all_names = tuple(sorted((*names, *add)))
    expanded = np.full((len(base), len(all_names), 7), np.nan)
    for j, c in enumerate(all_names):
        if c in add:
            z = add[c][offset : offset + len(base)]
            if not len(z) or z.shape != (len(z), 7):
                raise ValueError("misaligned delisted series")
            expanded[: len(z), j] = z
        else:
            expanded[:, j] = base[:, names.index(c)]
    expanded.setflags(write=False)
    return all_names, expanded


def scan(a: np.ndarray, begin: int, stop: int, step: int, window: int):
    """Asset-side necessary conditions, before a separate BTC history check."""
    if (step, window) not in (
        (STEP, LOOKBACK),
        (HOUR, HOUR * LENGTH),
    ) or not window <= begin < stop <= len(a):
        raise ValueError("invalid screening dates")
    reported = np.r_[0.0, np.nancumsum(a[:, 5])]
    ends = np.arange(begin, stop, step)
    day = reported[ends] - reported[ends - 288]
    high = ends[day >= 500000 - (1e-7 if step == STEP else 1e-8)]
    ok = strict = 0
    b = vintage(a)
    for i in high:
        raw = a[i - window : i]
        active = raw[-HOUR:, 6] > 0
        if (
            not active[-1]
            or active.sum() < 10
            or np.nansum(raw[-HOUR:, 5]) < 20000 - (1e-8 if step == STEP else 1e-9)
        ):
            continue
        if step == STEP:
            daily = np.nansum(raw[-288:, 5].reshape(48, STEP), axis=1)
            if np.quantile(daily, 0.25) * 0.005 < 10:
                continue
            valid = np.isfinite(raw[:, 3]).all()
            marked = np.isfinite(b[i - window : i, 3]).all()
        else:
            valid = (
                np.isfinite(raw[HOUR - 1 :: HOUR, 3]).all()
                and np.isfinite(raw[-288:, 5]).all()
            )
            marked = (
                np.isfinite(b[i - window + HOUR - 1 : i : HOUR, 3]).all()
                and np.isfinite(b[i - 288 : i, 5]).all()
            )
        strict += int(valid)
        ok += int(marked)
    return {
        "checked": len(ends),
        "peak_volume": float(day.max()),
        "volume": len(high),
        "strict": strict,
        "carry": ok,
    }


def read_tapes(root: Path):
    items = instruments()
    tapes = {}
    for k, pin in PINS.items():
        i = items[k]
        if i.expiration != EXPIRY * TICK_MS or i.listed > FIRST * TICK_MS:
            raise ValueError("wrong trading interval")
        tapes[k] = restore(_root(root, i.symbol + "-5m.npz"), pin, FIRST, EXPIRY)
    return tapes


def examine(tapes: dict[str, np.ndarray]):
    result = {}
    for key, pre, step, w in [
        ("v20", PAST * HORIZON, HOUR, HOUR * LENGTH),
        ("v21", TRAIN, STEP, LOOKBACK),
    ]:
        for sample in ("A", "B"):
            _, start, stop = calendar(sample)
            for segment, lo, hi in (
                ("training", start - pre, start),
                ("evaluation", start, min(stop, EXPIRY)),
            ):
                name = f"{key}-{sample}-{segment}"
                result[name] = {
                    k: scan(z, lo - FIRST, hi - FIRST, step, w)
                    for k, z in tapes.items()
                }
    return result


def sensitivity(primary: Path, aux: Path, version: str, tapes: dict[str, np.ndarray]):
    if version not in ("v20", "v21"):
        raise ValueError("unknown protocol")
    warm, start, stop = calendar("A")
    original, _, cube, _info = history("A", primary, aux)
    if warm != FIRST or len(cube) != stop - warm:
        raise ValueError("unexpected A calendar")
    names, data = merge(
        original, cube, {k: vintage(a) for k, a in tapes.items()}, warm - FIRST
    )
    del cube
    catalog = instruments()
    grids = tuple(Grid.from_item(catalog[k]) for k in names)
    if version == "v20":
        result = replay(names, grids, data, start=start)
        hist = result.history
    else:
        result = run(start, names, grids, data)
        hist = result.train
    if result.stop != stop:
        raise ValueError("unexpected simulation end")
    tr = np.bincount(hist["asset"], minlength=len(names))
    shown = np.bincount(result.scores["asset"], minlength=len(names))
    return {
        "additional": {
            k: {
                "training": int(tr[names.index(k)]),
                "forecasts": int(shown[names.index(k)]),
            }
            for k in tapes
        },
        "accounts": {k: b.summary() for k, b in result.books.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=("screen", "v20", "v21"), default="screen")
    args = p.parse_args()
    tapes = read_tapes(_root(args.root, "delisted"))
    if args.mode == "screen":
        ans = examine(tapes)
    else:
        ans = sensitivity(args.primary, _root(args.root, "extra"), args.mode, tapes)
    _save(_root(args.output.parent, args.output.name), ans)
    print(args.mode, ans.get("additional", len(ans)))


if __name__ == "__main__":
    main()
