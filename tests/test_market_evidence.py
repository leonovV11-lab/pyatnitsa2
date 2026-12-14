import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from market import MarketError, Quote
from market_evidence import (
    MarketSampler,
    QuoteEvidenceJournal,
    compare_prospective_policies,
    load_fresh_quotes,
)
from news_journal import HeadlineJournal

BASE = 1_700_000_000.0
EVENT = {"id": "event-1", "revision": "unique", "known_at": BASE - 600}


def quote(at, *, bid=99.0, ask=100.0):
    return Quote("BTC/USDT", "okx", bid, ask, 10.0, 9.0, at)


class QuoteEvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        connect = HeadlineJournal(Path(directory) / "evidence.sqlite3").connect
        self.journal = QuoteEvidenceJournal(connect)

    def test_entry_observations_keep_rejections_and_revisions(self):
        row = {"symbol": "BTC/USDT", "source": "fed", "event_id": "release",
               "revision": "r1", "decision": "price_outside_zone"}
        self.journal.record_entry_observations("okx", [row], as_of=BASE)
        self.journal.record_entry_observations("okx", [{**row, "decision": "eligible"}], as_of=BASE)
        self.journal.record_entry_observations("okx", [{**row, "revision": "r2", "decision": "eligible"}], as_of=BASE)
        self.assertEqual(self.journal.entry_observation_counts(), [
            {"venue": "okx", "source": "fed", "decision": "eligible", "n": 1},
            {"venue": "okx", "source": "fed", "decision": "price_outside_zone", "n": 1},
        ])

    def test_records_real_quotes_once_and_does_not_replace_them_with_better_prices(self):
        self.assertTrue(self.journal.record(EVENT, "macro", quote(BASE), as_of=BASE))
        self.assertFalse(self.journal.record(EVENT, "macro", quote(BASE + 1, ask=101), as_of=BASE + 1))
        self.assertEqual(self.journal.due_symbols("okx", as_of=BASE + 299), ())
        self.assertEqual(self.journal.due_symbols("okx", as_of=BASE + 300), ("BTC/USDT",))
        self.assertEqual(self.journal.observe(quote(BASE + 299, bid=104, ask=105), as_of=BASE + 300), 0)
        self.assertEqual(self.journal.observe(quote(BASE + 300, bid=103, ask=104), as_of=BASE + 301), 1)
        self.assertEqual(self.journal.observe(quote(BASE + 301, bid=104, ask=105), as_of=BASE + 301), 0)
        value = self.journal.report()["horizons"]["300"]
        self.assertEqual(value["observed"], 1)
        self.assertAlmostEqual(value["average_move_pct"], 3.0)
        self.assertEqual(value["positive_moves"], 1)

    def test_missing_windows_and_stale_baselines_are_never_backfilled(self):
        self.assertFalse(self.journal.record(EVENT, "macro", quote(BASE - 6), as_of=BASE))
        self.assertFalse(self.journal.record(EVENT, "macro", quote(BASE + 1), as_of=BASE))
        self.assertTrue(self.journal.record(EVENT, "macro", quote(BASE), as_of=BASE))
        self.assertEqual(self.journal.due_symbols("okx", as_of=BASE + 376), ())
        self.assertEqual(self.journal.observe(quote(BASE + 376), as_of=BASE + 376), 0)
        status = self.journal.report()
        self.assertEqual(status["provenance"], "public_market_quotes")
        self.assertEqual(status["horizons"]["300"]["missed"], 1)
        self.assertEqual(status["horizons"]["900"]["pending"], 1)

    def test_cohorts_keep_revisions_venues_and_families_separate(self):
        revised = {**EVENT, "revision": "corrected", "known_at": BASE + 1}
        self.assertTrue(self.journal.record(EVENT, "macro", quote(BASE), as_of=BASE))
        self.assertTrue(self.journal.record(revised, "macro", quote(BASE + 1), as_of=BASE + 1))
        self.assertTrue(self.journal.record({**EVENT, "id": "event-2"}, "energy",
                                           replace(quote(BASE), exchange="binance"), as_of=BASE))
        self.assertEqual(self.journal.observe(quote(BASE + 301, bid=102, ask=103), as_of=BASE + 301), 2)
        result = self.journal.report()
        cohorts = {(row["venue"], row["family"], row["revision"]): row for row in result["cohorts"]}
        self.assertEqual(set(cohorts), {("okx", "macro", "unique"), ("okx", "macro", "corrected"),
                                        ("binance", "energy", "unique")})
        self.assertEqual(cohorts["okx", "macro", "unique"]["horizons"]["300"]["observed"], 1)
        later = self.journal.report(start=BASE + 1, end=BASE + 400)
        self.assertEqual(later["samples"], 1)
        self.assertEqual(later["cohorts"][0]["revision"], "corrected")

    def test_legacy_database_preserves_checks_and_foreign_key_integrity(self):
        with closing(self.journal.connect()) as db, db:
            db.executescript("""
                DROP TABLE market_quote_samples;
                CREATE TABLE market_quote_samples (
                    id INTEGER PRIMARY KEY, event_id TEXT NOT NULL, revision TEXT NOT NULL,
                    family TEXT NOT NULL, venue TEXT NOT NULL, symbol TEXT NOT NULL,
                    observed_at REAL NOT NULL, bid REAL NOT NULL, ask REAL NOT NULL,
                    bid_size REAL NOT NULL, ask_size REAL NOT NULL,
                    UNIQUE(event_id, venue, symbol)
                );
            """)
        self.assertTrue(self.journal.record(EVENT, "macro", quote(BASE), as_of=BASE))
        self.assertEqual(self.journal.observe(quote(BASE + 300), as_of=BASE + 300), 1)

        def enforcing_connection():
            db = self.journal.connect()
            db.execute("PRAGMA foreign_keys=ON")
            return db

        migrated = QuoteEvidenceJournal(enforcing_connection)
        self.assertTrue(migrated.has_capture(EVENT["id"], "okx", "BTC/USDT", revision="unique"))
        self.assertTrue(migrated.record({**EVENT, "revision": "revised"}, "macro",
                                        quote(BASE + 301), as_of=BASE + 301))
        with closing(enforcing_connection()) as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(migrated.report()["horizons"]["300"]["observed"], 1)


class ProspectiveComparisonTests(unittest.TestCase):
    def test_pairing_counts_explicit_abstention_and_excludes_pre_freeze_tuning(self):
        common = {"event_id": "event-1", "venue": "okx", "family": "macro", "revision": "r1",
                  "observed_at": BASE + 30, "available_at": BASE + 35,
                  "provenance": "paper_replay", "net_pnl_usdt": 0.0}
        prior = {**common, "event_id": "earlier", "observed_at": BASE - 20, "available_at": BASE - 10}
        result = compare_prospective_policies(
            [prior, {**common, "net_pnl_usdt": -2.0}], [common],
            frozen_at=BASE, start=BASE + 10, end=BASE + 40, as_of=BASE + 50,
        )
        self.assertEqual((result["status"], result["matched_events"], result["net_delta_usdt"]),
                         ("complete", 1, 2.0))

    def test_tuning_overlap_and_incomplete_coverage_do_not_produce_net_delta(self):
        outcome = {"event_id": "event-1", "venue": "okx", "family": "macro", "revision": "r1",
                   "observed_at": BASE + 30, "available_at": BASE + 50,
                   "provenance": "paper_replay", "net_pnl_usdt": 3.0}
        for window in (
            {"frozen_at": BASE + 15, "start": BASE + 10, "end": BASE + 40, "as_of": BASE + 55},
            {"frozen_at": BASE, "start": BASE + 10, "end": BASE + 40, "as_of": BASE + 45},
        ):
            with self.subTest(window=window):
                result = compare_prospective_policies([outcome], [outcome], **window)
                self.assertNotEqual(result["status"], "complete")
                self.assertIsNone(result["net_delta_usdt"])


class MarketSamplerTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_initial_and_due_quotes_with_single_quote_fallback(self):
        directory = self.enterContext(TemporaryDirectory())
        journal = QuoteEvidenceJournal(HeadlineJournal(Path(directory) / "marks.sqlite3").connect)
        market = SimpleNamespace(exchange="okx", quotes=AsyncMock(side_effect=MarketError("unavailable")),
                                 quote=AsyncMock(return_value=quote(BASE)))
        sampler = MarketSampler(market, journal)
        with patch("market_evidence.time.time", return_value=BASE):
            self.assertEqual(await sampler.collect(EVENT, "macro", ["BTC/USDT", "BTC/USDT"]), 1)
            self.assertEqual(await sampler.collect(EVENT, "macro", ["BTC/USDT"]), 0)
        market.quote.return_value = quote(BASE + 900, bid=95, ask=97)
        with patch("market_evidence.time.time", return_value=BASE + 900):
            self.assertEqual(await sampler.sample_due(), 1)
        self.assertEqual(journal.report()["horizons"]["900"]["negative_moves"], 1)
        self.assertEqual(market.quote.await_count, 2)

    async def test_rechecks_batch_freshness_after_four_missing_book_requests(self):
        symbols = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "ADA/USDT", "LTC/USDT")
        wrong_venue = Quote("ETH/USDT", "binance", 99, 100, 1, 1, BASE)
        market = SimpleNamespace(
            exchange="okx",
            quotes=AsyncMock(return_value={"BTC/USDT": quote(BASE), "ETH/USDT": wrong_venue}),
            quote=AsyncMock(),
        )
        with patch("market_evidence.time.time", return_value=BASE) as clock:
            async def fetch(symbol):
                clock.return_value = BASE + 6
                return Quote(symbol, "okx", 99, 100, 1, 1, BASE + 6)

            market.quote.side_effect = fetch
            books = await load_fresh_quotes(market, (*symbols, symbols[0]))

        market.quotes.assert_awaited_once_with(symbols)
        self.assertEqual([args.args[0] for args in market.quote.await_args_list], list(symbols[1:5]))
        self.assertEqual(tuple(books), symbols[1:5])
