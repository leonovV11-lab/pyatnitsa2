import unittest

from research_headline_controls import compare_mention


class HeadlineControlTests(unittest.TestCase):
    def setUp(self):
        self.post = 1_800_000_000
        self.control = self.post - 86400
        self.event = {"id": "release", "revision": "r1", "source": "sec", "title": "Bitcoin",
                          "url": "https://www.sec.gov/newsroom/press-releases/1", "published_at": self.post - 700,
                          "known_at": self.post - 15, "fetched_at": self.post - 15, "verified_at": self.post - 15}
        peers = ("SOL/USD", "ETH/USD", "ADA/USD")
        # Prices are never used to choose which peers to include.
        candles = {s: {t + delta: (100, 100) for t in (self.control, self.post) for delta in (0, 300, 600)}
                   for s in ("BTC/USD", *peers)}
        for sym, control, post in zip(candles, [101, 100, 100, 100], [106, 101, 102, 110], strict=True):
            candles[sym][self.control + 600] = (100, control)
            candles[sym][self.post + 600] = (100, post)
        self.candles = candles
        self.kwargs = {"venue": "test", "candles": candles, "peers": peers, "as_of": self.post + 900,
                           "observed": ((self.control - 300, self.control + 900), (self.post - 300, self.post + 900)),
                           "other_events": []}

    def test_matched_basket_is_distinct_from_btc_and_cannot_create_a_forecast(self):
        row = compare_mention(self.event, "BTC/USD", **self.kwargs)
        self.assertEqual(row["first_post_event_open"], self.post)
        self.assertAlmostEqual(row["observed"]["return_pct"], 6)
        self.assertAlmostEqual(row["observed"]["excess_pp"], 4)
        self.assertAlmostEqual(row["observed"]["difference_in_differences_pp"], 3)
        self.assertIsNone(row["prediction"])
        self.assertNotIn("signal", row)

    def test_only_a_pre_bar_prediction_can_be_scored(self):
        call = {"event_id": "release", "revision": "r1", "venue": "test", "symbol": "BTC/USD",
                    "made_at": self.post - 1, "direction": "down"}
        result = compare_mention(self.event, "BTC/USD", prediction=call, **self.kwargs)
        self.assertFalse(result["observed"]["direction_correct"])
        for changes in ({"made_at": self.post}, {"made_at": self.post - 16}, {"revision": "r2"}):
            with self.assertRaises(ValueError):
                compare_mention(self.event, "BTC/USD", prediction={**call, **changes}, **self.kwargs)

    def test_missing_data_or_coincident_publications_do_not_create_a_zero(self):
        for changes, reason in (({"as_of": self.post + 899}, "horizon_not_closed"),
                                ({"observed": ()}, "coverage_gap"),
                                ({"other_events": [{"known_at": self.control + 22}]}, "overlap")):
            row = compare_mention(self.event, "BTC/USD", **{**self.kwargs, **changes})
            self.assertIsNone(row["observed"])
            self.assertEqual(row["reason"], reason)
        del self.candles["ETH/USD"][self.post + 300]
        self.assertEqual(compare_mention(self.event, "BTC/USD", **self.kwargs)["reason"], "incomplete_bars")

    def test_unverified_news_and_wrong_comparators_are_rejected(self):
        for changes in ({"verified_at": None}, {"url": "https://example.net/a"}, {"title": "Rates"}):
            with self.assertRaises(ValueError):
                compare_mention({**self.event, **changes}, "BTC/USD", **self.kwargs)
        for bad in ("BTC/USD", "ADA/USDT", "ETH/USD"):
            with self.assertRaises(ValueError):
                compare_mention(self.event, "BTC/USD", **{**self.kwargs, "peers": ("SOL/USD", "ETH/USD", bad)})
