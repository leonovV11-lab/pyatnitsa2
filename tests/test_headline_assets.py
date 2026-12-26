import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from news_journal import HeadlineJournal, classify_headline, headline_assets
from official_news import NewsItem


class HeadlineAssetTests(unittest.TestCase):
    def test_explicit_mentions_only_and_no_trading_permission(self):
        self.assertEqual(headline_assets("Bitcoinized Ethernet SOL ADA LINK ONE"), [])
        self.assertEqual(headline_assets("Bitcoin, Ethereum, $BTC and $SOL"), ["BTC", "ETH", "SOL"])
        self.assertEqual(classify_headline("doe", "Bitcoin reaches new high"), ("uncatalogued", False))

    def test_revisions_are_recorded_once_and_visible_only_after_first_observation(self):
        with TemporaryDirectory() as tmp:
            journal = HeadlineJournal(Path(tmp) / "headlines.sqlite")
            item = NewsItem("id", "sec", "SEC", "Bitcoin", "https://www.sec.gov/", 900, 920, "rev1")
            revised = replace(item, revision="rev2", title="Solana", fetched_at=955)
            journal.observe_batch([item, revised])
            self.assertIsNone(journal.observe(replace(item, fetched_at=977)))
            self.assertEqual(journal.current_news(919), [])
            original, = journal.current_news(954)
            self.assertEqual(original["mentioned_assets"], ["BTC"])
            self.assertEqual(original["publication_delay_seconds"], 20)
            self.assertEqual(journal.current_news(956)[0]["mentioned_assets"], ["SOL"])
