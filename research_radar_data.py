"""Pinned minute panels for the single follow-through check, see RADAR_FORWARD.md.

Download only retrieves public December files. Replay always reads local files.
August/September histories and current symbols do not decide who is eligible.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np

import research_crossspot_data as archive
import research_pressure_data as bybit
from research_crossspot_signals import DAY, EPOCH, WEEK
from research_crossspot_signals import END as NOVEMBER_END
from research_crossspot_study import acquire

DECEMBER = "2024-12"
BINANCE_END = NOVEMBER_END + 5 * WEEK
WARMUP = 29 * DAY
DECEMBER_END = archive.MINUTES + 31 * 1440


def download_december(previous: Path, root: Path):
    names, index_hash = archive._verified_index(previous)
    if root.resolve() == previous.resolve():
        raise ValueError("keep the new month separate")
    root.mkdir(exist_ok=True, parents=True)
    if not (root / "index.json").exists():
        if list(root.iterdir()):
            raise ValueError("expected a fresh directory")
        for f in (*previous.glob("page-*.xml"), previous / "index.json"):
            copyfile(f, root / f.name)
    if (names, index_hash) != archive._verified_index(root):
        raise ValueError("mismatched public directories")
    return Counter(archive.download(root, workers=5, december=True).values())


def inventory(previous: Path, extra: Path):
    _, evidence = acquire(previous)
    names, index_hash = archive._verified_index(extra)
    if index_hash != evidence["index_sha256"]:
        raise ValueError("inventory changed")
    raw = archive._read(extra / "download.json", 2_000_000)
    status = json.loads(raw, object_pairs_hook=archive._object)
    required = {archive._name(s, DECEMBER, december=True) for s in names}
    if set(status) != required or not set(status.values()) <= {"available", "absent"}:
        raise ValueError("incomplete new month")
    local = {k for k in status if status[k] == "available"}
    if not local or archive._local_files(extra) != local | {
        k + ".CHECKSUM" for k in local
    }:
        raise ValueError("ambiguous new archives")
    manifest = sha256()
    for name in sorted(local):
        digest = archive._digest(name, archive._read(extra / (name + ".CHECKSUM"), 512))
        if sha256(archive._read(extra / name, archive.MAX_ZIP)).hexdigest() != digest:
            raise ValueError("digest changed")
        manifest.update(f"{digest}  {name}\n".encode())
    # Include every pair with any available month used for warm-up or evaluation.
    monthly = evidence["files"]
    pool = tuple(
        s
        for s in names
        if archive._name(s, DECEMBER, december=True) in local
        or any(
            monthly[archive._name(s, m)]["status"] == "available"
            for m in archive.MONTHS[1:]
        )
    )
    report = {
        "prior_sha256": evidence["manifest_sha256"],
        "new_sha256": manifest.hexdigest(),
        "download_sha256": sha256(raw).hexdigest(),
        "index_sha256": index_hash,
        "december_files": dict(Counter(status.values())),
        "symbols": len(pool),
    }
    return pool, report, local, monthly


def decode_december(root: Path, name: str):
    data = archive.checked_csv(
        name,
        archive._read(root / name, archive.MAX_ZIP),
        archive._read(root / (name + ".CHECKSUM"), 512),
    )
    return archive._parse(data, archive.MINUTES, DECEMBER_END)


class BinancePanel:
    start = NOVEMBER_END
    end = BINANCE_END
    venue = "binance"

    def __init__(self, previous: Path, extra: Path):
        self.names, self.evidence, self.extra_files, self.prior_files = inventory(
            previous, extra
        )
        self.previous, self.extra = previous, extra

    def load(self, symbol: str) -> np.ndarray:
        # Decoding keeps missing rows as NaN. No price interpolation or ticker survivorship screen.
        start = (self.start - WARMUP - EPOCH) // 60
        end = (self.end - EPOCH) // 60
        x = np.full((end - start, 6), np.nan)
        if symbol not in self.names:
            raise ValueError("unknown market")
        for i, month in enumerate((*archive.MONTHS[1:], DECEMBER), 1):
            if month == DECEMBER:
                name = archive._name(symbol, month, december=True)
                if name not in self.extra_files:
                    continue
                idx, values = decode_december(self.extra, name)
            else:
                name = archive._name(symbol, month)
                doc = self.prior_files[name]
                if doc["status"] == "absent":
                    continue
                idx, values, digest = archive._month(self.previous, name, i)
                if doc["sha256"] != digest:
                    raise ValueError("different prior month")
            keep = (idx >= start) & (idx < end)
            x[idx[keep] - start] = values[keep, :6]
        return x


class BybitPanel:
    start = bybit.START
    end = bybit.END
    venue = "bybit"

    def __init__(self, db: Path):
        self.db = db
        manifest = (db / "manifest.json").read_bytes()
        docs = json.loads(manifest)
        if tuple(r["symbol"] for r in docs) != bybit.ASSETS:
            raise ValueError("Bybit inventory changed")
        self.names = tuple(s + "USDT" for s in bybit.ASSETS)
        self.docs = dict(zip(self.names, docs, strict=True))
        self.evidence = {
            "manifest_sha256": sha256(manifest).hexdigest(),
            "symbols": len(self.names),
        }

    def load(self, symbol: str) -> np.ndarray:
        x = bybit.read_market(self.db, self.docs[symbol]).minute
        return x[
            (self.start - WARMUP - bybit.DATA_START) // 60 : (
                self.end - bybit.DATA_START
            )
            // 60
        ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("download", "check"))
    cli.add_argument("previous", type=Path)
    cli.add_argument("december", type=Path)
    args = cli.parse_args()
    if args.command == "download":
        counts = download_december(args.previous, args.december)
        print(counts)
        if set(counts) - {"available", "absent"}:
            raise SystemExit(1)
    else:
        p = BinancePanel(args.previous, args.december)
        observed = inactive = 0
        for f in sorted(p.extra_files):
            stamps, rows = decode_december(args.december, f)
            observed += len(stamps)
            inactive += int((rows[:, 6] == 0).sum())
        print(
            json.dumps(
                {
                    **p.evidence,
                    "december_rows": observed,
                    "december_inactive": inactive,
                },
                indent=2,
            )
        )
