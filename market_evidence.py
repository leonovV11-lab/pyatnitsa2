"""Measure subsequent public prices for candidates without creating any trade records."""

import asyncio
import json
import math
import time
from contextlib import closing

from market import DEFAULT_QUOTE_MAX_AGE, MarketError, Quote
from news_journal import emit

HORIZONS_SECONDS = (300, 900, 3600)
SAMPLING_INTERVAL = 15
OBSERVATION_WINDOW = 75
MAX_DUE_SYMBOLS = 32
MAX_SINGLE_QUOTES = 4
MAX_REPORTED_COHORTS = 24

_SAMPLE_SCHEMA = """
    id INTEGER PRIMARY KEY, event_id TEXT NOT NULL, revision TEXT NOT NULL,
    family TEXT NOT NULL, venue TEXT NOT NULL, symbol TEXT NOT NULL,
    observed_at REAL NOT NULL, bid REAL NOT NULL, ask REAL NOT NULL,
    bid_size REAL NOT NULL, ask_size REAL NOT NULL,
    UNIQUE(event_id, revision, venue, symbol)
"""
_CHECK_SCHEMA = """
    sample_id INTEGER NOT NULL REFERENCES {samples}(id),
    horizon_seconds INTEGER NOT NULL, due_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', observed_at REAL, observed_bid REAL,
    observed_bid_size REAL, price_move_pct REAL,
    PRIMARY KEY(sample_id, horizon_seconds)
"""
_HORIZON_TOTALS = """
    SUM(c.status='pending') AS pending, SUM(c.status='observed') AS observed,
    SUM(c.status='missed') AS missed, AVG(c.price_move_pct) AS average_move_pct,
    SUM(CASE WHEN c.price_move_pct>0 THEN 1 ELSE 0 END) AS positive_moves,
    SUM(CASE WHEN c.price_move_pct<0 THEN 1 ELSE 0 END) AS negative_moves
"""
_SAMPLE_WINDOW = "s.observed_at>=? AND (? IS NULL OR s.observed_at<?)"


def _horizon_report():
    return {
        str(horizon): {"pending": 0, "observed": 0, "missed": 0, "average_move_pct": None,
                       "positive_moves": 0, "negative_moves": 0}
        for horizon in HORIZONS_SECONDS
    }


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _comparison_outcomes(rows, start, end, as_of):
    paired = {}
    pending = 0
    for row in rows:
        observed = row.get("observed_at")
        if not _finite(observed):
            raise ValueError("missing opportunity time")
        if not start <= observed < end:
            continue
        identity = tuple(row.get(key) for key in ("event_id", "venue", "family", "revision"))
        available, net = row.get("available_at"), row.get("net_pnl_usdt")
        provenance = row.get("provenance")
        if (
            any(not isinstance(key, str) or not key.strip() for key in identity)
            or identity in paired
            or not _finite(available) or available < observed
            or not _finite(net) or provenance not in ("paper_journal", "paper_replay")
        ):
            raise ValueError("invalid or duplicate paper outcome")
        if available > as_of:
            pending += 1
        paired[identity] = (observed, provenance, net)
    return paired, pending


def compare_prospective_policies(baseline, candidate, *, frozen_at, start, end, as_of) -> dict:
    """Compare supplied matched paper opportunities after both policy rules were frozen.

    Provide one row per event, venue, family and revision for each policy, including
    explicit zero P&L for abstentions. observed_at is the common opportunity time
    and available_at is when the policy's outcome was known. Use net USDT P&L after
    costs. Completeness concerns the supplied paired rows, not market coverage.
    """
    result = {"status": "invalid_window", "matched_events": 0, "matched_observations": 0,
              "net_delta_usdt": None, "baseline_net_usdt": None, "candidate_net_usdt": None}
    if not all(_finite(value) for value in (frozen_at, start, end, as_of)) or not 0 <= frozen_at < start < end <= as_of:
        return result
    try:
        reference, reference_pending = _comparison_outcomes(baseline, start, end, as_of)
        experiment, experiment_pending = _comparison_outcomes(candidate, start, end, as_of)
        shared = reference.keys() & experiment.keys()
        result.update(
            status="incomplete_coverage", matched_events=len({key[0] for key in shared}),
            matched_observations=len(shared), baseline_observations=len(reference), candidate_observations=len(experiment),
        )
        if not shared or reference.keys() != experiment.keys() or reference_pending or experiment_pending:
            return result
        if any(reference[key][:2] != experiment[key][:2] for key in shared):
            return result
        # Stable accumulation order makes a reordered export reproduce the same result.
        keys = sorted(shared)
        before = math.fsum(reference[key][2] for key in keys)
        after = math.fsum(experiment[key][2] for key in keys)
        delta = after - before
        if not _finite(delta):
            raise ValueError("paper P&L difference is not finite")
    except (AttributeError, OverflowError, TypeError, ValueError):
        result["status"] = "invalid_outcomes"
        return result
    result.update(status="complete", net_delta_usdt=delta, baseline_net_usdt=before, candidate_net_usdt=after)
    return result


def _current(quote: Quote, as_of: float) -> bool:
    return (
        0 <= as_of - quote.observed_at <= DEFAULT_QUOTE_MAX_AGE
        and all(math.isfinite(price) and price > 0 for price in (quote.bid, quote.ask, quote.bid_size, quote.ask_size))
        and quote.bid <= quote.ask
    )


async def _single_quote(market, symbol) -> Quote | None:
    try:
        return await market.quote(symbol)
    except MarketError:
        return None


async def load_fresh_quotes(market, symbols) -> dict[str, Quote]:
    """Read the requested books in one batch, then retry up to four missing symbols."""
    requested = tuple(dict.fromkeys(symbols))
    if not requested:
        return {}
    try:
        batch = await market.quotes(requested)
    except MarketError:
        batch = {}
    now = time.time()
    available = {symbol: book for symbol, book in batch.items()
                 if symbol in requested and book.symbol == symbol and book.exchange == market.exchange
                 and _current(book, now)}
    missing = [symbol for symbol in requested if symbol not in available][:MAX_SINGLE_QUOTES]
    fallback = await asyncio.gather(*(_single_quote(market, symbol) for symbol in missing))
    now = time.time()
    available.update({symbol: book for symbol, book in zip(missing, fallback, strict=True)
                      if book is not None and book.symbol == symbol and book.exchange == market.exchange})
    return {symbol: book for symbol, book in available.items() if _current(book, now)}


class QuoteEvidenceJournal:
    def __init__(self, connect):
        self.connect = connect
        with closing(connect()) as db, db:
            db.executescript(f"""
                CREATE TABLE IF NOT EXISTS market_quote_samples ({_SAMPLE_SCHEMA});
                CREATE TABLE IF NOT EXISTS market_quote_checks (
                    {_CHECK_SCHEMA.format(samples="market_quote_samples")}
                );
                CREATE INDEX IF NOT EXISTS market_quote_checks_due ON market_quote_checks(status, due_at);
            """)
            self._migrate_samples(db)
            db.execute("""
                CREATE TABLE IF NOT EXISTS market_entry_observations (
                    venue TEXT NOT NULL, symbol TEXT NOT NULL, source TEXT NOT NULL,
                    event_id TEXT NOT NULL, revision TEXT NOT NULL, minute REAL NOT NULL,
                    observed_at REAL NOT NULL, decision TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(venue,symbol,source,event_id,revision,minute)
                )
            """)

    @staticmethod
    def _migrate_samples(db):
        """Preserve sample IDs and existing checks while allowing corrected event revisions."""
        db.execute("BEGIN IMMEDIATE")
        if db.execute("""
            SELECT COUNT(*) FROM pragma_index_list('market_quote_samples') il
            JOIN pragma_index_info(il.name) ii
            WHERE il.origin='u' AND ii.name='revision'
        """).fetchone()[0]:
            return
        db.execute(f"CREATE TABLE market_quote_samples_revised ({_SAMPLE_SCHEMA})")
        db.execute("INSERT INTO market_quote_samples_revised SELECT * FROM market_quote_samples")
        db.execute(f"""CREATE TABLE market_quote_checks_revised (
            {_CHECK_SCHEMA.format(samples="market_quote_samples_revised")}
        )""")
        db.execute("INSERT INTO market_quote_checks_revised SELECT * FROM market_quote_checks")
        db.execute("DROP TABLE market_quote_checks")
        db.execute("DROP TABLE market_quote_samples")
        db.execute("ALTER TABLE market_quote_samples_revised RENAME TO market_quote_samples")
        db.execute("ALTER TABLE market_quote_checks_revised RENAME TO market_quote_checks")
        db.execute("CREATE INDEX market_quote_checks_due ON market_quote_checks(status, due_at)")

    def record_entry_observations(self, venue: str, rows: list[dict], *, as_of: float) -> None:
        """Freeze the first measured result for each opportunity and minute."""
        if not rows:
            return
        with closing(self.connect()) as db, db:
            db.executemany("""
                INSERT OR IGNORE INTO market_entry_observations
                VALUES(?,?,?,?,?,?,?,?,?)
            """, ((venue, row["symbol"], row["source"], row["event_id"], row["revision"], as_of // 60 * 60,
                  as_of, row["decision"], json.dumps(row, ensure_ascii=False, allow_nan=False)) for row in rows))

    def entry_observation_counts(self) -> list[dict]:
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute("""
                SELECT venue,source,decision,COUNT(*) AS n FROM market_entry_observations
                GROUP BY venue,source,decision ORDER BY venue,source,decision
            """)]

    def has_capture(self, event_id, venue, symbol, *, revision=None) -> bool:
        with closing(self.connect()) as db:
            return db.execute("""
                SELECT 1 FROM market_quote_samples WHERE event_id=? AND venue=? AND symbol=?
                    AND (? IS NULL OR revision=?) LIMIT 1
            """, (event_id, venue, symbol, revision, revision)).fetchone() is not None

    def record(self, event, family, quote: Quote, *, as_of: float) -> bool:
        if not _current(quote, as_of) or quote.observed_at < event["known_at"]:
            return False
        with closing(self.connect()) as db, db:
            inserted = db.execute("""
                INSERT OR IGNORE INTO market_quote_samples
                    (event_id, revision, family, venue, symbol, observed_at, bid, ask, bid_size, ask_size)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (event["id"], event["revision"], family, quote.exchange, quote.symbol, quote.observed_at,
                  quote.bid, quote.ask, quote.bid_size, quote.ask_size))
            if inserted.rowcount == 0:
                return False
            db.executemany("""
                INSERT INTO market_quote_checks (sample_id, horizon_seconds, due_at) VALUES (?, ?, ?)
            """, [(inserted.lastrowid, horizon, quote.observed_at + horizon) for horizon in HORIZONS_SECONDS])
            return True

    def due_symbols(self, venue, *, as_of: float, limit: int = MAX_DUE_SYMBOLS) -> tuple[str, ...]:
        with closing(self.connect()) as db, db:
            db.execute("""
                UPDATE market_quote_checks SET status='missed'
                WHERE status='pending' AND due_at<? AND sample_id IN (
                    SELECT id FROM market_quote_samples WHERE venue=?
                )
            """, (as_of - OBSERVATION_WINDOW, venue))
            rows = db.execute("""
                SELECT s.symbol FROM market_quote_checks c JOIN market_quote_samples s ON s.id=c.sample_id
                WHERE s.venue=? AND c.status='pending' AND c.due_at<=?
                GROUP BY s.symbol ORDER BY MIN(c.due_at), s.symbol LIMIT ?
            """, (venue, as_of, limit))
            return tuple(row["symbol"] for row in rows)

    def observe(self, quote: Quote, *, as_of: float) -> int:
        if not _current(quote, as_of):
            return 0
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("""
                SELECT c.sample_id, c.horizon_seconds, s.ask
                FROM market_quote_checks c JOIN market_quote_samples s ON s.id=c.sample_id
                WHERE s.venue=? AND s.symbol=? AND c.status='pending'
                    AND c.due_at<=? AND c.due_at>=?
            """, (quote.exchange, quote.symbol, quote.observed_at, as_of - OBSERVATION_WINDOW)).fetchall()
            updates = []
            for row in rows:
                move = (quote.bid / row["ask"] - 1) * 100
                if math.isfinite(move):
                    updates.append((quote.observed_at, quote.bid, quote.bid_size, move,
                                    row["sample_id"], row["horizon_seconds"]))
            db.executemany("""
                UPDATE market_quote_checks
                SET status='observed', observed_at=?, observed_bid=?, observed_bid_size=?, price_move_pct=?
                WHERE sample_id=? AND horizon_seconds=?
            """, updates)
            return len(updates)

    def report(self, *, start: float = 0, end: float | None = None) -> dict:
        """Summarize quote samples captured in [start, end), with subsequent checks to date."""
        if not _finite(start) or start < 0 or (end is not None and (not _finite(end) or end <= start)):
            raise ValueError("Invalid quote evidence window")
        window = (start, end, end)
        horizons = _horizon_report()
        cohorts = {}
        cohort_count = 0
        with closing(self.connect()) as db:
            samples, events = db.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT s.event_id) FROM market_quote_samples s WHERE {_SAMPLE_WINDOW}",
                window,
            ).fetchone()
            rows = db.execute(f"""
                SELECT c.horizon_seconds, {_HORIZON_TOTALS}
                FROM market_quote_checks c JOIN market_quote_samples s ON s.id=c.sample_id
                WHERE {_SAMPLE_WINDOW} GROUP BY c.horizon_seconds
            """, window)
            for row in rows:
                result = dict(row)
                horizons[str(result.pop("horizon_seconds"))] = result
            rows = db.execute(f"""
                WITH filtered AS (
                    SELECT s.* FROM market_quote_samples s WHERE {_SAMPLE_WINDOW}
                ), grouped AS (
                    SELECT venue, family, revision, COUNT(*) AS samples, COUNT(DISTINCT event_id) AS distinct_events,
                           MAX(observed_at) AS latest_observed_at, COUNT(*) OVER () AS cohort_count
                    FROM filtered GROUP BY venue, family, revision
                    ORDER BY latest_observed_at DESC, venue, family, revision LIMIT ?
                )
                SELECT g.*, c.horizon_seconds, {_HORIZON_TOTALS}
                FROM grouped g JOIN filtered s USING (venue, family, revision)
                    JOIN market_quote_checks c ON s.id=c.sample_id
                GROUP BY g.venue, g.family, g.revision, c.horizon_seconds
                ORDER BY g.latest_observed_at DESC, g.venue, g.family, g.revision, c.horizon_seconds
            """, (*window, MAX_REPORTED_COHORTS))
            for row in rows:
                result = dict(row)
                cohort_count = result.pop("cohort_count")
                dimensions = tuple(row[key] for key in ("venue", "family", "revision"))
                cohort = cohorts.setdefault(dimensions, {key: result[key] for key in (
                    "venue", "family", "revision", "samples", "distinct_events", "latest_observed_at",
                )})
                if "horizons" not in cohort:
                    cohort["horizons"] = _horizon_report()
                horizon = str(result.pop("horizon_seconds"))
                cohort["horizons"][horizon] = {key: value for key, value in result.items() if key not in cohort}
        return {"provenance": "public_market_quotes", "samples": samples,
                "distinct_events": events, "horizons": horizons, "cohort_count": cohort_count,
                "cohorts": list(cohorts.values()), "window": {"start": start, "end": end}}


class MarketSampler:
    def __init__(self, market, journal: QuoteEvidenceJournal):
        self.market = market
        self.journal = journal

    async def collect(self, event, family, symbols) -> int:
        pending = [symbol for symbol in dict.fromkeys(symbols)
                   if not self.journal.has_capture(
                       event["id"], self.market.exchange, symbol, revision=event["revision"],
                   )]
        books = await load_fresh_quotes(self.market, pending)
        now = time.time()
        recorded = sum(self.journal.record(event, family, book, as_of=now) for book in books.values())
        if pending:
            emit({"type": "market_quote_evidence", "venue": self.market.exchange, "event_id": event["id"],
                  "family": family, "revision": event["revision"], "requested": len(pending), "fresh": len(books),
                  "missing": len(pending) - len(books), "samples_added": recorded})
        return recorded

    async def sample_due(self) -> int:
        symbols = self.journal.due_symbols(self.market.exchange, as_of=time.time())
        books = await load_fresh_quotes(self.market, symbols)
        now = time.time()
        observed = sum(self.journal.observe(book, as_of=now) for book in books.values())
        if symbols:
            emit({"type": "market_quote_evidence", "venue": self.market.exchange, "requested": len(symbols),
                  "fresh": len(books), "missing": len(symbols) - len(books), "horizons_observed": observed})
        return observed

    async def run(self):
        while True:
            await self.sample_due()
            await asyncio.sleep(SAMPLING_INTERVAL)
