"""Versioned historical-only experiment. Seal all decisions before pricing their results."""

from __future__ import annotations

import argparse
import gzip
import json
import tempfile
from pathlib import Path

from research_calibrated_audit import audit
from research_calibrated_data import fingerprints, read_inputs
from research_calibrated_forecast import EARLY, START, STUDIES, setup, stream
from research_calibrated_replay import OUT, PRED, score
from research_forecast_data import EXTRA, FIRST, WEEK
from research_forecast_parallel import concurrency
from research_forecast_study import SOURCE, read
from research_relay_study import digest, write

LOCK = "frozen.json"
TIME = "timing.json"
RESULT = "result.json"
FILES = ("weekly.csv", "orders.csv", OUT, *(s + ".json" for s in STUDIES))
MODULES = ("audit", "data", "forecast", "metrics", "model", "replay", "study")


def protocol(folder: Path) -> dict:
    root = Path(__file__).resolve().parent
    files = (
        [f"research_{s}.py" for s in SOURCE]
        + [f"research_calibrated_{s}.py" for s in MODULES]
        + ["weekly_goal.py"]
    )
    return {
        "version": 2,
        "first": FIRST,
        "earlier": EARLY,
        "weeks": EXTRA,
        "input": fingerprints(folder),
        "code": {f: digest(root / f) for f in files},
    }


def encode(block: dict) -> bytes:
    return (
        json.dumps(
            block,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def setup_run(folder: Path):
    market = read_inputs(folder)
    main = market.panels["binance"]
    models = setup(main, START), setup(main, FIRST)
    return market, models


def seal(folder: Path, out: Path, workers: int):
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError("Choose an empty directory for each study")
    spec = protocol(folder)
    market, models = setup_run(folder)
    trace = []
    total = 0
    issued = 0
    n = 0
    with (
        (out / PRED).open("xb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=4
        ) as tape,
    ):
        for block in stream(market, models, workers, trace):
            tape.write(encode(block))
            total += len(block["rows"])
            issued += sum(r["p_net"] is not None for r in block["rows"])
            n += 1
            if n % 20 == 0:
                print("Sealed batches", n, flush=True)
    if n != (FIRST - EARLY) // WEEK + EXTRA or protocol(folder) != spec:
        raise ValueError("Unstable inputs or partial decisions")
    write(out / TIME, {"batches": trace})
    write(
        out / LOCK,
        {
            "spec": spec,
            "workers": workers,
            "parallel": concurrency(trace),
            "timing": digest(out / TIME),
            "models": [m.digest() for m in models],
            "predictions": digest(out / PRED),
            "rows": total,
            "issued": issued,
            "weeks": n,
        },
    )


def check(folder: Path, out: Path) -> dict:
    lock = read(out / LOCK)
    if (
        lock["spec"] != protocol(folder)
        or lock["predictions"] != digest(out / PRED)
        or lock["timing"] != digest(out / TIME)
        or lock["parallel"] != concurrency(read(out / TIME)["batches"])
    ):
        raise ValueError("Changed predictions, timing, data or sources")
    return lock


def evaluate(folder: Path, out: Path):
    lock = check(folder, out)
    if any((out / f).exists() for f in (*FILES, RESULT)):
        raise FileExistsError("Refusing to overwrite a scored run")
    market = read_inputs(folder)
    summary = score(out, market)
    if check(folder, out) != lock:
        raise ValueError("Inputs changed during scoring")
    result = {
        "studies": summary,
        "artifacts": {f: digest(out / f) for f in FILES},
        "frozen": digest(out / LOCK),
    }
    write(out / RESULT, result)
    write(
        out / "verification.json",
        {"result": digest(out / RESULT), "frozen": digest(out / LOCK)},
    )


def verify(folder: Path, out: Path, workers: int = 0) -> dict:
    lock = check(folder, out)
    info = read(out / RESULT)
    if (
        read(out / "verification.json")
        != {"result": digest(out / RESULT), "frozen": digest(out / LOCK)}
        or info["frozen"] != digest(out / LOCK)
        or info["artifacts"] != {f: digest(out / f) for f in FILES}
    ):
        raise ValueError("Corrupted result")
    report = {
        "frozen": info["frozen"],
        "result": digest(out / RESULT),
        "workers": workers,
    }
    if not workers:
        return report
    market, models = setup_run(folder)
    if lock["models"] != [m.digest() for m in models]:
        raise ValueError("Different fit")
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        n = rows = 0
        trace = []
        with (
            gzip.open(out / PRED, "rb") as raw,
            gzip.open(fresh / PRED, "wb", compresslevel=1) as copy,
        ):
            for b in stream(market, models, workers, trace):
                packet = encode(b)
                if packet != raw.readline():
                    raise ValueError(f"Recomputed decision mismatch on {b['stamp']}")
                copy.write(packet)
                n += 1
                rows += len(b["rows"])
                if n % 20 == 0:
                    print("Reproduced batches", n, flush=True)
            if raw.read(1) or n != lock["weeks"] or rows != lock["rows"]:
                raise ValueError("Incomplete replay")
        if score(fresh, market) != info["studies"] or info["artifacts"] != {
            f: digest(fresh / f) for f in FILES
        }:
            raise ValueError("Portfolio or outcome replay mismatch")
        report.update(
            reproduced=rows, parallel=concurrency(trace), artifacts=len(FILES)
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["audit", "seal", "score", "verify"])
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9))
    args = p.parse_args()
    if args.mode == "audit":
        write(args.output, audit(args.data))
    elif args.mode == "seal":
        seal(args.data, args.output, args.workers or 3)
        print("Prediction SHA-256", digest(args.output / PRED))
    elif args.mode == "score":
        evaluate(args.data, args.output)
        print("Result SHA-256", digest(args.output / RESULT))
    else:
        print(
            json.dumps(
                verify(args.data, args.output, args.workers or 0), sort_keys=True
            )
        )


if __name__ == "__main__":
    main()
