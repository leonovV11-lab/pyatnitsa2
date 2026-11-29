import sqlite3
import unittest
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

    def test_onboarding_prompts_persists_balance_and_starts_until_deadline(self):
        first = self.reply(1, "/start welcome")
        self.assertIn("Пятница на связи", first.text)
        first_state = required(first.session)
        self.assertEqual(first_state.phase, "balance")
        second = self.state(2, "80,25 USDT")
        self.assertEqual(second.phase, "duration")
        self.assertEqual(second.budget, Decimal("80.25"))
        self.assertEqual(second.id, first_state.id)

        self.journal = SessionJournal(self.connect)
        reminder = self.reply(3, "/start")
        self.assertEqual(reminder.session, second)
        self.assertIn("Сколько работаем", reminder.text)
        started = self.reply(4, "2ч", offset=5)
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
        second = self.state(2, "120")
        self.journal = SessionJournal(self.connect)
        self.assertIsNone(self.handle(1, "/start"))
        self.assertIsNone(self.handle(2, "120"))
        self.assertEqual(self.journal.get(ROUTE, as_of=START), second)

        started = self.state(3, "30 минут", offset=20)
        self.assertIsNone(self.handle(3, "30 минут", offset=21))
        self.assertEqual(self.state(4, "/start", offset=22), started)
        self.assertEqual(started.id, first.id)
        self.assertIsNone(self.handle(5, "999", offset=23))

    def test_invalid_balance_and_duration_keep_the_current_prompt(self):
        self.handle(1, "/start")
        for update_id, invalid in enumerate(("0", "-10", "NaN", "Infinity", "1e4", "100 USD"), 2):
            self.assertEqual(self.state(update_id, invalid).phase, "balance")
        self.assertIsNone(self.handle(9, "/unknown"))
        self.assertIsNone(self.handle(10, "  "))
        self.handle(11, "50")
        for update_id, invalid in enumerate(("0", "-1ч", "NaN", "25ч", "1e3", "две"), 12):
            self.assertEqual(self.state(update_id, invalid).phase, "duration")
        self.assertEqual(self.state(18, "45").ends_at, START + 45 * 60)

    def test_custom_time_button_keeps_draft_and_accepts_combined_duration(self):
        self.handle(1, "/start")
        draft = self.state(2, "25")
        prompt = self.reply(3, "Своё время")
        self.assertEqual(prompt.session, draft)
        self.assertIn("до 19:30", prompt.text)
        self.assertIsNone(prompt.event)
        for index, invalid in enumerate(("1ч 60м", "24ч 1м", "0ч 0м"), 4):
            self.assertEqual(self.state(index, invalid).phase, "duration")
        started = self.state(7, "1ч 25м", offset=4)
        self.assertEqual(started.ends_at, START + 4 + 85 * 60)

    def test_moscow_clock_time_ends_today_without_preserving_seconds(self):
        now = int(datetime(2026, 11, 29, 14, 0, 10, tzinfo=UTC).timestamp())
        offset = now - START
        self.handle(1, "/start", offset=offset)
        self.handle(2, "50", offset=offset)
        for index, invalid in enumerate(("до 17:00", "до 17:01", "до 24:00", "завтра до 19:30"), 3):
            self.assertEqual(self.state(index, invalid, offset=offset).phase, "duration")
        started = self.reply(7, "до 19:30", offset=offset)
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
        self.handle(2, "50", offset=offset)
        past = self.state(3, "до 00:30", offset=offset)
        self.assertEqual(past.phase, "duration")
        overnight = self.reply(4, "завтра до 00:30", offset=offset)
        deadline = datetime(2026, 11, 29, 21, 30, tzinfo=UTC).timestamp()
        self.assertEqual(required(overnight.session).ends_at, deadline)
        self.assertIn("30.11 00:30 МСК", overnight.text)

    def test_stop_records_end_and_keeps_completed_session_until_new_start(self):
        self.handle(1, "/start")
        self.handle(2, "500")
        started = self.state(3, "1 час")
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
        self.assertEqual(new_draft.phase, "balance")

    def test_can_cancel_a_draft_and_status_and_help_do_not_start_a_session(self):
        self.assertIsNone(self.reply(1, "/status").session)
        self.assertIn("/stop", self.reply(2, "/help").text)
        self.assertIsNone(self.journal.get(ROUTE, as_of=START))
        self.handle(3, "/start")
        canceled = self.state(4, "/stop")
        self.assertEqual(canceled.phase, "ended")
        self.assertIsNone(canceled.started_at)
        self.assertEqual(self.state(5, "/start").phase, "balance")

    def test_natural_expiry_can_be_claimed_once_even_after_new_draft_and_restart(self):
        self.handle(1, "/start")
        self.handle(2, "50")
        started = self.state(3, "30м")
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
