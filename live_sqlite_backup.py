"""Copy and verify live SQLite state through SQLite's online backup API."""

import argparse
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

_LIVE_TABLES = {"live_sessions", "signal_positions", "signal_order_links", "trade_notices"}
_WAIT_SECONDS = 15


def copy_live_database(source: str | Path, destination: str | Path) -> Path:
    """Publish a verified standalone copy to a previously unused destination."""
    source = Path(source).resolve(strict=True)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False,
    ) as file:
        temporary = Path(file.name)
    deadline = time.monotonic() + _WAIT_SECONDS

    def bounded_progress(status: int, _remaining: int, _total: int) -> None:
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) and time.monotonic() >= deadline:
            raise TimeoutError("SQLite did not provide a consistent snapshot in time")

    try:
        with (
            closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as live,
            closing(sqlite3.connect(temporary)) as copy,
        ):
            live.backup(copy, progress=bounded_progress)
            copy.execute("PRAGMA journal_mode=DELETE").fetchall()
            if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("SQLite snapshot failed integrity check")
            tables = {row[0] for row in copy.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
            if not _LIVE_TABLES <= tables:
                raise ValueError("SQLite snapshot is missing the current trade session schema")
        with temporary.open("r+b") as file:
            os.fsync(file.fileno())
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    options = parser.parse_args()
    try:
        destination = copy_live_database(options.source, options.destination)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"SQLite snapshot failed: {error}\n")
    print(f"Verified SQLite snapshot: {destination}")


if __name__ == "__main__":
    main()
