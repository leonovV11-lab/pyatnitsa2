"""Build a resumable, offline V26 cache of all observed USDT pairs.

A partial cache can never be used by the replay. Sealing requires the
manifest and the contents of each archive, every source CSV receipt and
every bar file. Symbol exclusions never affect the raw coverage report.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_verify import require
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_okx_source import FIAT, instruments, sha
from research_launch_panel import safe_npz
from research_launch_universe_source import CATALOGUE, begin_ms, dates, read_archive

CASH = FIAT | frozenset(
    (
        "DAI",
        "USDD",
        "TUSD",
        "USDK",
        "FDUSD",
        "BUSD",
        "PAX",
        "USDP",
        "EURT",
        "EURS",
        "EURC",
        "USDE",
        "USDF",
        "USDJ",
        "GUSD",
        "USDB",
        "USD0",
        "PYUSD",
        "USDH",
        "USDQ",
        "USDZ",
        "SUSD",
        "FRAX",
        "BRL",
        "TRY",
        "EUR",
        "GBP",
        "AUD",
        "JPY",
        "USD",
        "USDC",
        "EURR",
        "USDS",
        "USDL",
        "USDA",
        "AUSD",
        "BUIDL",
    )
)
METALS = frozenset(("PAXG", "XAUT", "XAU", "XAG", "XAUT0"))


CATALOGUES = {
    "spring": "e8e69cc6d21d5222321c282761e4f3ec9a452bb5773b1895232cec701d025a81",
    "video": "9b06241324036421b4ac8a55a71117462331f02276fe0e909852ba4f4960e526",
    "extra": "297f52483a54fca18028fc7e8ca64620bba071377533548b1d49449520972d4b",
    "year": CATALOGUE,
    "past": "2c9fa0b3ad619cefc440b76247a4d6a8d6fa1d9fbb0f44c401f77a415e44edf1",
    "next": "b014ee85c9bc1d7bdba5ebbd5eaadc660a5d9643a43bd9d6a2c66bbd8d630361",
}


@lru_cache(maxsize=6)
def calendar(period: str):
    if period == "spring":
        return tuple(
            (date(2024, 4, 30) + timedelta(days=j)).isoformat() for j in range(83)
        )
    if period == "video":
        return ("2026-12-31",)
    if period == "extra":
        return tuple(
            (date(2024, 9, 9) + timedelta(days=j)).isoformat() for j in range(53)
        )
    if period == "year":
        return dates()
    if period == "past":
        return tuple(
            (date(2024, 11, 1) + timedelta(days=j)).isoformat() for j in range(212)
        )
    if period == "next":
        return tuple(
            (date(2026, 7, 2) + timedelta(days=j)).isoformat() for j in range(182)
        )
    raise ValueError("unknown inventory")


def label(tag: str, period: str = "year"):
    require(tag in calendar(period), "unplanned day")
    return tag + ".npz"


@lru_cache(maxsize=1)
def exclusions():
    return {k for k, v in instruments().items() if v.category != "1"}


@lru_cache(maxsize=4096)
def symbol_class(name: str):
    require(re.fullmatch(r"[A-Z0-9]{1,30}-USDT", name), "unexpected name")
    k = name[:-5]
    if k in CASH:
        return "cash"
    if k in METALS:
        return "metal"
    if k in exclusions():
        return "other_category"
    if k.startswith(("TEST", "XTEST")):
        return "test"
    if re.search(r"[235][LS]$", k):
        return "leveraged"
    return "crypto"


def symbols(seq):
    names = tuple(str(k) for k in seq)
    require(
        0 < len(names) <= 1600 and tuple(sorted(set(names))) == names,
        "duplicate or unsorted symbols",
    )
    for k in names:
        symbol_class(k)
    return names


def active_names(seq):
    return tuple(k for k in symbols(seq) if symbol_class(k) == "crypto")


def valid(names, bars):
    symbols(names)
    require(
        bars.dtype == np.float64 and bars.shape == (288, len(names), 6),
        "bad bar tensor",
    )
    good = np.isfinite(bars).all(axis=2)
    require(np.all(good | np.isnan(bars).all(axis=2)), "partial quote")
    o, h, l, c, v, q = bars[good].T
    eps = 5e-8 + 32 * np.spacing(q)
    require(
        np.all(
            (l > 0)
            & (l <= np.minimum(o, c))
            & (h >= np.maximum(o, c))
            & (v >= 0)
            & (q >= 0)
            & ((v == 0) == (q == 0))
            & (q >= l * v - eps)
            & (q <= h * v + eps)
        ),
        "wrong aggregate",
    )


def day(root: Path, tag: str, pin: str, period: str = "year"):
    path = _file(_root(root, label(tag, period)))
    require(
        path.stat().st_size <= 32_000_000 and file_hash(path) == pin, "unsealed day"
    )
    q = unpack(path)
    require(
        set(q) == {"names", "bars"} and q["names"].dtype.kind == "U", "foreign columns"
    )
    names = symbols(q["names"])
    valid(names, q["bars"])
    return names, q["bars"]


ACTIVE = "active-minutes-v1"


def same_aggregation(a: dict, b: dict):
    """Old manifests omit the flag. Never silently combine both methods."""
    for info in (a, b):
        require(
            "aggregation" not in info or info["aggregation"] == ACTIVE,
            "unknown aggregation",
        )
    require(a.get("aggregation") == b.get("aggregation"), "mixed aggregation")


def commit(
    root: Path,
    tag: str,
    names,
    bars,
    totals,
    meta,
    period: str = "year",
    *,
    traded: bool = True,
):
    valid(names, bars)
    dst = _file(_root(root, label(tag, period)))
    receipt = _root(root, "receipts") / (tag + ".json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        x, a = day(root, tag, file_hash(dst), period)
        require(
            names == x and np.array_equal(a, bars, equal_nan=True),
            "conflicting staged bars",
        )
    else:
        safe_npz(dst, names=np.asarray(names, dtype=str), bars=bars)
    r = {
        "date": tag,
        "data_sha256": file_hash(dst),
        "zip_sha256": meta["sha256"],
        "csv_sha256": meta["member_sha256"],
        "counts": totals,
        "names": list(names),
    }
    if traded:
        r["aggregation"] = ACTIVE
    if receipt.exists():
        same_aggregation(r, read_json(receipt))
    _save(receipt, r)
    return r


def read_json(p: Path, pin: str | None = None):
    body = _read(_file(p), 3_000_000)
    if pin is not None:
        require(sha(body) == pin, "wrong manifest or receipt")
    return json.loads(body, object_pairs_hook=_object)


def read_seal(root: Path, pin: str, period: str = "year"):
    m = read_json(_root(root, "manifest.json"), pin)
    require(
        m["venue"] == "OKX spot"
        and m["catalogue_sha256"] == CATALOGUES[period]
        and set(m["sha256"]) == {label(t, period) for t in calendar(period)}
        and set(m["receipts"]) == set(calendar(period))
        and m["days"] == len(calendar(period)),
        "partial cache",
    )
    total: Counter = Counter()
    labels = set()
    for t in calendar(period):
        r = read_json(_root(root, "receipts") / (t + ".json"), m["receipts"][t])
        same_aggregation(m, r)
        require(
            r["date"] == t and r["data_sha256"] == m["sha256"][label(t, period)],
            "different day",
        )
        labels.update(symbols(r["names"]))
        total.update(r["counts"])
    require(
        sorted(labels) == m["names"]
        and dict(total) == m["counts"]
        and list(active_names(sorted(labels))) == m["active"],
        "wrong inventory",
    )
    return m


def build(
    src: Path,
    out: Path,
    pin: str | None = None,
    period: str = "year",
    *,
    traded: bool = True,
):
    catalogue = read_json(_root(src, "catalogue.json"), CATALOGUES[period])
    require(
        set(catalogue["archives"]) == set(calendar(period)), "missing catalog entries"
    )
    manifest = None
    if pin:
        manifest = read_json(_root(src, "manifest.json"), pin)
        require(
            manifest["zip_count"] == len(calendar(period))
            and manifest["sha256"]["catalogue.json"] == CATALOGUES[period]
            and set(manifest["archives"]) == set(calendar(period)),
            "wrong input inventory",
        )
    out = _root(out.parent, out.name)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    receipts = {}
    labels = set()
    total: Counter = Counter()
    for j, t in enumerate(calendar(period), 1):
        name = label(t, period)
        check = "checks/" + t + ".json"
        data = "zip/" + t + ".zip"
        archive = _file(_root(src, data))
        if manifest is None and not archive.is_file():
            break
        meta = read_json(
            _root(src, check), manifest["sha256"][check] if manifest else None
        )
        require(
            meta["path"] == data
            and int(meta["dateTs"]) == begin_ms(t)
            and all(meta[k] == v for k, v in catalogue["archives"][t].items()),
            "different receipt",
        )
        if manifest is not None:
            require(
                meta == manifest["archives"][t]
                and meta["sha256"] == manifest["sha256"][data],
                "different ZIP receipt",
            )
        receipt = _root(out, "receipts") / (t + ".json")
        if receipt.exists():
            r = read_json(receipt)
            same_aggregation({"aggregation": ACTIVE} if traded else {}, r)
            require(
                r["date"] == t
                and r["zip_sha256"] == meta["sha256"]
                and r["csv_sha256"] == meta["member_sha256"]
                and r["data_sha256"] == file_hash(_file(_root(out, name))),
                "cache pin mismatch",
            )
            if manifest is not None:
                require(file_hash(archive) == meta["sha256"], "changed input ZIP")
        else:
            try:
                names, b, counts = read_archive(archive, t, meta, traded=traded)
            except Exception as exc:
                raise ValueError(f"review {t}: {exc}") from exc
            r = commit(out, t, names, b, counts, meta, period, traded=traded)
            del b
        total.update(r["counts"])
        labels.update(symbols(r["names"]))
        hashes[name] = r["data_sha256"]
        receipts[t] = file_hash(receipt)
        if j == 1 or j % 10 == 0 or j == len(calendar(period)):
            print(j, t, len(labels), total["complete"], flush=True)
    if not pin:
        return {"staged": len(hashes)}
    doc = {
        "venue": "OKX spot",
        "previous_sha256": pin,
        "catalogue_sha256": CATALOGUES[period],
        "days": len(hashes),
        "sha256": hashes,
        "receipts": receipts,
        "counts": dict(total),
        "names": sorted(labels),
        "active": list(active_names(sorted(labels))),
        "excluded": {
            k: symbol_class(k) for k in sorted(labels) if symbol_class(k) != "crypto"
        },
    }
    if traded:
        doc["aggregation"] = ACTIVE
    path = out / "manifest.json"
    _save(path, doc)
    digest = file_hash(path)
    require(read_seal(out, digest, period) == doc, "reopen failure")
    return {
        "days": len(hashes),
        "symbols": len(labels),
        "crypto": len(doc["active"]),
        "sha256": digest,
        "counts": dict(total),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--period", choices=tuple(CATALOGUES), default="year")
    p.add_argument(
        "--legacy-calendar",
        action="store_true",
        help="Reproduce pre-V31 calendar OHLC only",
    )
    gr = p.add_mutually_exclusive_group(required=True)
    gr.add_argument("--seal")
    gr.add_argument("--stage", action="store_true")
    a = p.parse_args()
    if a.seal is not None and not re.fullmatch("[0-9a-f]{64}", a.seal):
        raise ValueError("invalid SHA")
    print(build(a.archives, a.output, a.seal, a.period, traded=not a.legacy_calendar))


if __name__ == "__main__":
    main()
