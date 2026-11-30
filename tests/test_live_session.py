import sqlite3
import unittest
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from live_session import SessionJournal

ROUTE = "owner-private-route"
START = 1_700_000_000
T = TypeVar("T")


def required(value: T | None) -> T:
    assert value is not None
    return value


class SessionJournalTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "live.sqlite3"
        self.journal = SessionJournal(self.connect)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def handle(self, update_id, text, *, offset=0):
        return self.journal.handle(ROUTE, update_id, text, as_of=START + offset)

    def reply(self, update_id, text, *, offset=0):
        return required(self.handle(update_id, text, offset=offset))

    def state(self, update_id, text, *, offset=0):
        return required(self.reply(update_id, text, offset=offset).session)

    def start(self, update_id, *, offset=0):
        self.handle(1000 + update_id, "Нет активов", offset=offset)
        return self.reply(update_id, "Начать", offset=offset)

    def test_initial_holdings_are_requested_and_scoped_to_the_new_session(self):
        self.handle(1, "/start")
        prompt = self.reply(2, "Binance, 100 USDT, 30м")
        self.assertIn("Какая крипта", prompt.text)
        self.assertIn("Binance", prompt.text)
        self.assertIsNone(self.journal.active(ROUTE, as_of=START))
        for update_id, invalid in enumerate(("BTC 0", "BTC NaN", "ETH -1", "BTC, BTC"), 3):
            self.assertEqual(self.state(update_id, invalid).phase, "holdings")
        draft = self.state(7, "У меня есть BTC 0,0123456789, ETH")
        self.assertEqual(draft.phase, "confirm")
        self.assertEqual(draft.starting_holdings, (("BTC", Decimal("0.0123456789")), ("ETH", None)))
        self.journal = SessionJournal(self.connect)
        active = self.state(8, "Начать")
        self.assertEqual(active.starting_holdings, draft.starting_holdings)
        self.assertIn("BTC", self.reply(9, "/status").text)
        self.handle(10, "/stop")
        self.handle(11, "/start")
        second = self.state(12, "OKX, 50 USDT, 30м")
        self.assertEqual(second.phase, "holdings")
        self.assertIsNone(second.starting_holdings)
        skipped = self.state(13, "Пропустить")
        self.assertTrue(skipped.holdings_answered)
        self.assertIsNone(skipped.starting_holdings)

    def choose_okx(self, *, offset=0):
        return self.state(100, "OKX", offset=offset)

    def test_onboarding_prompts_persists_balance_and_starts_until_deadline(self):
        first = self.reply(1, "/start welcome")
        self.assertIn("Пятница на связи", first.text)
        first_state = required(first.session)
        self.assertEqual(first_state.phase, "venue")
        chosen = self.choose_okx()
        self.assertEqual(chosen.venue, "okx")
        second = self.state(2, "80,25 USDT")
        self.assertEqual(second.phase, "duration")
        self.assertEqual(second.budget, Decimal("80.25"))
        self.assertEqual(second.id, first_state.id)

        self.journal = SessionJournal(self.connect)
        reminder = self.reply(3, "/start")
        self.assertEqual(reminder.session, second)
        self.assertIn("Сколько работаем", reminder.text)
        self.assertEqual(self.state(4, "2ч").phase, "holdings")
        started = self.start(5, offset=5)
        started_state = required(started.session)
        self.assertEqual(started.event, "started")
        self.assertEqual(started_state.started_at, START + 5)
        self.assertEqual(started_state.ends_at, START + 7205)
        self.assertIn("МСК", started.text)
        self.assertEqual(self.journal.active(ROUTE, as_of=START + 7204), started_state)

        latest = required(self.journal.get(ROUTE, as_of=START + 7205))
        self.assertEqual(latest.phase, "ended")
        self.assertEqual(latest.id, started_state.id)
        self.assertIsNone(self.journal.active(ROUTE, as_of=START + 7205))
        self.assertIsNone(self.journal.get("different-route", as_of=START + 7205))

    def test_repeated_updates_do_not_advance_draft_or_replace_active_session(self):
        first = self.state(1, "/start")
        self.choose_okx()
        second = self.state(2, "120")
        self.journal = SessionJournal(self.connect)
        self.assertIsNone(self.handle(1, "/start"))
        self.assertIsNone(self.handle(2, "120"))
        self.assertEqual(self.journal.get(ROUTE, as_of=START), second)

        self.assertEqual(self.state(3, "30 минут").phase, "holdings")
        self.assertIsNone(self.handle(3, "30 минут", offset=21))
        started = required(self.start(6, offset=20).session)
        self.assertEqual(self.state(4, "/start", offset=22), started)
        self.assertEqual(started.id, first.id)
        self.assertIsNone(self.handle(5, "999", offset=23))

    def test_invalid_balance_and_duration_keep_the_current_prompt(self):
        self.handle(1, "/start")
        self.choose_okx()
        for update_id, invalid in enumerate(("0", "-10", "NaN", "Infinity", "1e4", "100 USD"), 2):
            self.assertEqual(self.state(update_id, invalid).phase, "balance")
        self.assertIsNone(self.handle(9, "/unknown"))
        self.assertIsNone(self.handle(10, "  "))
        self.handle(11, "50")
        for update_id, invalid in enumerate(("0", "-1ч", "NaN", "25ч", "1e3", "две"), 12):
            self.assertEqual(self.state(update_id, invalid).phase, "duration")
        self.assertEqual(self.state(18, "45").phase, "holdings")
        self.assertEqual(required(self.start(19).session).ends_at, START + 45 * 60)

    def test_custom_time_button_keeps_draft_and_accepts_combined_duration(self):
        self.handle(1, "/start")
        self.choose_okx()
        draft = self.state(2, "25")
        prompt = self.reply(3, "Своё время")
        self.assertEqual(prompt.session, draft)
        self.assertIn("до 19:30", prompt.text)
        self.assertIsNone(prompt.event)
        for index, invalid in enumerate(("1ч 60м", "24ч 1м", "0ч 0м"), 4):
            self.assertEqual(self.state(index, invalid).phase, "duration")
        self.assertEqual(self.state(7, "1ч 25м", offset=4).phase, "holdings")
        started = required(self.start(8, offset=4).session)
        self.assertEqual(started.ends_at, START + 4 + 85 * 60)

    def test_moscow_clock_time_ends_today_without_preserving_seconds(self):
        now = int(datetime(2026, 11, 29, 14, 0, 10, tzinfo=UTC).timestamp())
        offset = now - START
        self.handle(1, "/start", offset=offset)
        self.choose_okx(offset=offset)
        self.handle(2, "50", offset=offset)
        for index, invalid in enumerate(("до 17:00", "до 17:01", "до 24:00", "завтра до 19:30"), 3):
            self.assertEqual(self.state(index, invalid, offset=offset).phase, "duration")
        self.assertEqual(self.state(7, "до 19:30", offset=offset).phase, "holdings")
        started = self.start(8, offset=offset)
        deadline = datetime(2026, 11, 29, 16, 30, tzinfo=UTC).timestamp()
        self.assertEqual(required(started.session).ends_at, deadline)
        self.assertIn("29.11 19:30 МСК", started.text)
        self.journal = SessionJournal(self.connect)
        self.assertIsNotNone(self.journal.active(ROUTE, as_of=deadline - 1))
        self.assertIsNone(self.journal.active(ROUTE, as_of=deadline))

    def test_overnight_deadline_requires_explicit_tomorrow(self):
        now = int(datetime(2026, 11, 29, 20, 45, 10, tzinfo=UTC).timestamp())
        offset = now - START
        self.handle(1, "/start", offset=offset)
        self.choose_okx(offset=offset)
        self.handle(2, "50", offset=offset)
        past = self.state(3, "до 00:30", offset=offset)
        self.assertEqual(past.phase, "duration")
        self.assertEqual(self.state(4, "завтра до 00:30", offset=offset).phase, "holdings")
        overnight = self.start(5, offset=offset)
        deadline = datetime(2026, 11, 29, 21, 30, tzinfo=UTC).timestamp()
        self.assertEqual(required(overnight.session).ends_at, deadline)
        self.assertIn("30.11 00:30 МСК", overnight.text)

    def test_stop_records_end_and_keeps_completed_session_until_new_start(self):
        self.handle(1, "/start")
        self.choose_okx()
        self.handle(2, "500")
        self.handle(3, "1 час")
        started = required(self.start(7).session)
        stopped = self.reply(4, "/stop", offset=42)
        stopped_state = required(stopped.session)
        self.assertEqual(stopped.event, "stopped")
        self.assertEqual(stopped_state.phase, "ended")
        self.assertEqual(stopped_state.id, started.id)
        self.assertEqual(stopped_state.ends_at, START + 42)
        self.assertEqual(self.state(5, "/status", offset=50), stopped_state)
        self.assertIsNone(self.journal.active(ROUTE, as_of=START + 50))
        self.assertIsNone(self.journal.claim_finished(ROUTE, as_of=START + 3600))
        new_draft = self.state(6, "/start", offset=60)
        self.assertNotEqual(new_draft.id, started.id)
        self.assertEqual(new_draft.phase, "venue")

    def test_can_cancel_a_draft_and_status_and_help_do_not_start_a_session(self):
        self.assertIsNone(self.reply(1, "/status").session)
        self.assertIn("/stop", self.reply(2, "/help").text)
        self.assertIsNone(self.journal.get(ROUTE, as_of=START))
        self.handle(3, "/start")
        canceled = self.state(4, "/stop")
        self.assertEqual(canceled.phase, "ended")
        self.assertIsNone(canceled.started_at)
        self.assertEqual(self.state(5, "/start").phase, "venue")

    def test_natural_expiry_can_be_claimed_once_even_after_new_draft_and_restart(self):
        self.handle(1, "/start")
        self.choose_okx()
        self.handle(2, "50")
        self.handle(3, "30м")
        started = required(self.start(5).session)
        self.assertIsNone(self.journal.claim_finished(ROUTE, as_of=START + 1799))
        draft = self.state(4, "/start", offset=1800)
        self.assertNotEqual(draft.id, started.id)
        finished = required(self.journal.claim_finished(ROUTE, as_of=START + 1801))
        self.assertEqual(finished.id, started.id)
        self.assertEqual(finished.phase, "ended")
        self.assertEqual(finished.ends_at, START + 1800)
        self.journal = SessionJournal(self.connect)
        self.assertIsNone(self.journal.claim_finished(ROUTE, as_of=START + 1802))
        self.assertEqual(self.journal.get(ROUTE, as_of=START + 1802), draft)

    def test_reselects_venue_each_session_and_keeps_the_original_after_switch(self):
        first = self.reply(1, "/start")
        self.assertEqual(required(first.session).phase, "venue")
        self.assertEqual(first.venue_options, ("OKX", "Binance"))
        self.assertEqual(self.state(2, "Сегодня на Binance, 100,50 USDT, 30м").phase, "holdings")
        self.assertIsNone(self.journal.active(ROUTE, as_of=START))
        original = required(self.start(3, offset=10).session)
        self.assertEqual(original.venue, "binance")
        self.assertEqual(original.budget, Decimal("100.50"))
        self.assertEqual(original.ends_at, START + 1810)
        self.assertIsNone(self.handle(4, "OKX", offset=11))

        self.journal = SessionJournal(self.connect)
        new = self.reply(5, "/start", offset=1810)
        self.assertIsNone(required(new.session).venue)
        self.assertEqual(new.venue_options, ("Binance", "OKX"))
        self.assertEqual(self.state(6, "OKX, 55 USDT, 30м", offset=1810).phase, "holdings")
        second = required(self.start(7, offset=1810).session)
        self.assertEqual(second.venue, "okx")
        self.assertNotEqual(second.id, original.id)
        finished = required(self.journal.claim_finished(ROUTE, as_of=START + 1810))
        self.assertEqual(finished.venue, "binance")
        self.assertEqual(finished.id, original.id)

    def test_changes_only_the_selected_field_and_revalidates_absolute_time(self):
        now = int(datetime(2026, 11, 29, 14, 0, tzinfo=UTC).timestamp())
        offset = now - START
        self.handle(1, "/start", offset=offset)
        self.state(2, "ОКХ, 70, до 17:01", offset=offset)
        prior = self.state(102, "BTC", offset=offset)
        self.assertEqual(prior.phase, "confirm")
        edit = self.reply(3, "Изменить", offset=offset)
        self.assertTrue(edit.edit_options)
        self.assertEqual(self.state(4, "Биржа", offset=offset).phase, "venue")
        self.journal = SessionJournal(self.connect)
        edited = self.state(5, "Бинанс", offset=offset)
        self.assertEqual(edited.phase, "holdings")
        self.assertIsNone(edited.starting_holdings)
        self.assertEqual(edited.budget, prior.budget)
        self.assertEqual(edited.ends_at, prior.ends_at)
        expired = required(self.start(6, offset=offset + 1).session)
        self.assertEqual(expired.phase, "duration")
        self.assertIsNone(self.journal.active(ROUTE, as_of=now + 1))

    def test_migrates_old_started_rows_and_rechecks_venue_for_legacy_drafts(self):
        path = self.path.with_name("legacy.sqlite3")

        def connect():
            return sqlite3.connect(path)

        with closing(connect()) as db, db:
            db.executescript("""
                CREATE TABLE live_sessions (
                    id INTEGER PRIMARY KEY, route TEXT NOT NULL,
                    phase TEXT NOT NULL CHECK (phase IN ('balance', 'duration', 'active', 'ended')),
                    budget TEXT, started_at REAL, ends_at REAL
                );
            """)
            db.executemany(
                "INSERT INTO live_sessions(route,phase,budget,started_at,ends_at) VALUES (?,?,?,?,?)",
                ((ROUTE, "active", "50", START, START + 60), ("draft", "duration", "75", None, None)),
            )
        migrated = SessionJournal(connect)
        live = required(migrated.active(ROUTE, as_of=START))
        self.assertEqual(live.venue, "okx")
        draft = required(migrated.get("draft", as_of=START))
        self.assertEqual(draft.phase, "venue")
        self.assertEqual(draft.budget, Decimal(75))
        self.assertEqual(required(migrated.claim_finished(ROUTE, as_of=START + 60)).venue, "okx")
