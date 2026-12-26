import asyncio
import gzip
import ssl
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast
from unittest.mock import patch

from aiohttp import ClientSession

from official_news import (
    SOURCES,
    NewsSource,
    fetch_official_news,
    parse_feed,
    source_transport_status,
)

NVIDIA = NewsSource(
    "nvidia", "NVIDIA Newsroom", "https://nvidianews.nvidia.com/cats/press_release.xml",
    "nvidianews.nvidia.com", "/news/",
)
FED = NewsSource(
    "fed", "Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml",
    "www.federalreserve.gov", "/newsevents/pressreleases/",
)
NOW = datetime(2026, 11, 24, tzinfo=UTC).timestamp()
REGISTERED_SOURCES = {source.slug: source for source in SOURCES}


def rss(*items):
    return ("<rss version='2.0'><channel>" + "".join(items) + "</channel></rss>").encode()


def entry(path="/news/source-statement", published="Mon, 23 Nov 2026 13:55:00 GMT", description="First version"):
    return (
        "<item><title> Fictional company announcement </title>"
        f"<link>{path}</link><pubDate>{published}</pubDate>"
        f"<description>{description}</description></item>"
    )


class Response:
    def __init__(self, status, data=b"", headers=None):
        self.status = status
        self.data = data
        self.headers = headers or {}
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def iter_chunked(self, size):
        for i in range(0, len(self.data), size):
            await asyncio.sleep(0)
            yield self.data[i:i + size]


class Session:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses[url]


class ParseOfficialFeedTests(unittest.TestCase):
    def test_rss_records_source_time_and_revision(self):
        first, = parse_feed(rss(entry()), NVIDIA, fetched_at=NOW)
        revised, = parse_feed(rss(entry(description="A corrected detail")), NVIDIA, fetched_at=NOW + 10)
        self.assertEqual(first.url, "https://nvidianews.nvidia.com/news/source-statement")
        self.assertEqual(first.title, "Fictional company announcement")
        self.assertEqual((first.source, first.publisher), ("nvidia", "NVIDIA Newsroom"))
        self.assertEqual(first.published_at, datetime(2026, 11, 23, 13, 55, tzinfo=UTC).timestamp())
        self.assertEqual(first.fetched_at, NOW)
        self.assertEqual(first.id, revised.id)
        self.assertNotEqual(first.revision, revised.revision)

    def test_untrusted_non_article_and_future_links_are_ignored(self):
        feed = rss(
            entry("https://nvidianews.nvidia.com.invalid/news/claimed"),
            entry("https://nvidianews.nvidia.com@other.invalid/news/claimed"),
            entry("https://nvidianews.nvidia.com:81/news/claimed"),
            entry("https://nvidianews.nvidia.com/news/../rss"),
            entry("https://nvidianews.nvidia.com/cats/corporate.xml"),
            entry(published="Wed, 25 Nov 2026 00:00:01 GMT"),
            entry(published="upcoming Monday"),
            entry(published="Mon, 23 Nov 2026 13:55:00"),
            entry(),
        )
        items = parse_feed(feed, NVIDIA, fetched_at=NOW)
        self.assertEqual([item.url for item in items], ["https://nvidianews.nvidia.com/news/source-statement"])

    def test_atom_ignores_entry_without_publication_timestamp(self):
        feed = b'''<feed xmlns="http://www.w3.org/2005/Atom">
          <entry><title>Fictional company announcement</title>
          <link rel="alternate" href="/news/source-statement"/>
          <published>2026-11-23T14:55:00+01:00</published></entry>
          <entry><title>Untimed</title><link href="/news/untimed"/>
          <updated>2026-11-23T15:00:00Z</updated></entry>
        </feed>'''
        item, = parse_feed(feed, NVIDIA, fetched_at=NOW)
        self.assertEqual(item.published_at, datetime(2026, 11, 23, 13, 55, tzinfo=UTC).timestamp())

    def test_xml_declarations_and_non_feed_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_feed(b'<!DOCTYPE rss [<!ENTITY x "text">]><rss>&x;</rss>', NVIDIA, fetched_at=NOW)
        with self.assertRaises(ValueError):
            parse_feed('<!DOCTYPE rss [<!ENTITY x "text">]><rss>&x;</rss>'.encode("utf-16le"), NVIDIA, fetched_at=NOW)
        with self.assertRaises(ValueError):
            parse_feed(b"<html><head></head></html>", NVIDIA, fetched_at=NOW)

    def test_publisher_release_guid_merges_aliases_without_merging_distinct_guids(self):
        def numbered(path, release):
            return entry(path).replace("</item>", f"<guid isPermaLink='false'>{release}</guid></item>")

        first = numbered("/news/first-copy", "release-2026-77")
        alias = numbered("/news/alternate-copy", "release-2026-77")
        second = numbered("/news/distinct-release", "release-2026-78")
        same, = parse_feed(rss(alias), NVIDIA, fetched_at=NOW)
        originals = parse_feed(rss(first, alias, second), NVIDIA, fetched_at=NOW)
        self.assertEqual(len(originals), 2)
        self.assertIn(same.id, {item.id for item in originals})
        revised, = parse_feed(rss(alias.replace("First version", "Corrected")), NVIDIA, fetched_at=NOW)
        self.assertEqual(same.id, revised.id)
        self.assertNotEqual(same.revision, revised.revision)

    def test_opaque_guid_reused_by_a_publisher_retains_occurrence_time(self):
        original = entry().replace("</item>", "<guid isPermaLink='false'>current</guid></item>")
        previous = original.replace("13:55:00", "12:00:00")
        self.assertEqual(len(parse_feed(rss(original, previous), NVIDIA, fetched_at=NOW)), 2)

    def test_reused_release_link_keeps_separate_event_ids(self):
        source = NewsSource("bls", "BLS", "https://www.bls.gov/feed/cpi.rss", "www.bls.gov", "/news.release/", True)
        newest, oldest = parse_feed(rss(entry("/news.release/cpi.htm"), entry(
            "/news.release/cpi.htm", "Mon, 23 Nov 2026 12:00:00 GMT",
        )), source, fetched_at=NOW)
        self.assertNotEqual(newest.id, oldest.id)

    def test_sec_releases_require_official_host_and_release_paths(self):
        source = REGISTERED_SOURCES["sec"]
        self.assertEqual(source.feed_url, "https://www.sec.gov/news/pressreleases.rss")
        release = "https://www.sec.gov/newsroom/press-releases/2026-119-example"
        item, = parse_feed(rss(
            entry(release, "Mon, 23 Nov 2026 09:55:00 -0500"),
            entry("http://www.sec.gov/newsroom/press-releases/2026-120-claimed"),
            entry(release.replace("www.sec.gov", "www.sec.gov.invalid")),
            entry("/about/claimed-release"),
        ), source, fetched_at=NOW)
        self.assertEqual((item.source, item.url), ("sec", release))
        self.assertEqual(item.published_at, datetime(2026, 11, 23, 14, 55, tzinfo=UTC).timestamp())

    def test_boe_accepts_rate_decision_and_news_paths_with_zulu_time(self):
        source = REGISTERED_SOURCES["boe"]
        self.assertEqual(source.feed_url, "https://www.bankofengland.co.uk/rss/news")
        rate_decision = "/monetary-policy-summary-and-minutes/2026/november-2026"
        press_release = "/news/2026/november/example"
        items = parse_feed(rss(
            entry(rate_decision, "Mon, 23 Nov 2026 12:00:00 Z"),
            entry(press_release),
            entry("/monetary-policy-summary-and-minutes-adjacent/2026/example"),
            entry("/minutes/2026/november/example"),
        ), source, fetched_at=NOW)
        self.assertEqual({item.url for item in items}, {
            f"https://www.bankofengland.co.uk{rate_decision}", f"https://www.bankofengland.co.uk{press_release}",
        })
        self.assertEqual(items[-1].published_at, datetime(2026, 11, 23, 12, tzinfo=UTC).timestamp())

    def test_boj_canonicalizes_its_legacy_links_and_filters_other_paths(self):
        source = REGISTERED_SOURCES["boj"]
        self.assertEqual(source.feed_url, "https://www.boj.or.jp/en/rss/whatsnew.xml")
        release = "http://www.boj.or.jp/en/mopo/mpmdeci/mpr_2026/example.pdf"
        item, = parse_feed(rss(
            entry(release, "Tue, 24 Nov 2026 08:50:00 +0900"),
            entry("http://www.boj.or.jp:80/en/mopo/mpmdeci/mpr_2026/claimed.pdf"),
            entry(release.replace("www.boj.or.jp", "www.boj.or.jp@other.invalid")),
            entry(release.replace("www.boj.or.jp", "www.boj.or.jp.invalid")),
            entry("/en/statistics/bis/example.htm"),
        ), source, fetched_at=NOW)
        self.assertEqual((item.source, item.url), ("boj", release.replace("http:", "https:")))
        self.assertEqual(item.published_at, datetime(2026, 11, 23, 23, 50, tzinfo=UTC).timestamp())

    def test_ecb_canonicalizes_its_duplicate_leading_slashes(self):
        source = REGISTERED_SOURCES["ecb"]
        path = "/press/pr/date/2026/html/example.en.html"
        base = "https://www.ecb.europa.eu"
        item, = parse_feed(rss(
            entry(f"{base}/{path}"),
            entry(f"{base}.invalid/{path}"),
            entry(f"{base}//press/%2e%2e/claimed.en.html"),
        ), source, fetched_at=NOW)
        canonical, = parse_feed(rss(entry(f"{base}{path}")), source, fetched_at=NOW)
        self.assertEqual((item.source, item.url), ("ecb", f"{base}{path}"))
        self.assertEqual(item.id, canonical.id)

    def test_eia_requires_a_unique_article_id(self):
        source = REGISTERED_SOURCES["eia"]
        base = "/todayinenergy/detail.php"
        item, = parse_feed(rss(
            entry(f"{base}?id=68504", "Mon, 23 Nov 2026 09:00:00 EST"),
            entry(f"{base}?id="),
            entry(f"{base}?id=0"),
            entry(f"{base}?id=68504&amp;id=68505"),
            entry("/todayinenergy/about.php?id=68504"),
        ), source, fetched_at=NOW)
        self.assertEqual(item.url, f"https://www.eia.gov{base}?id=68504")
        self.assertEqual(item.published_at, datetime(2026, 11, 23, 14, tzinfo=UTC).timestamp())

    def test_eia_decodes_the_publisher_encoding_without_allowing_xml_entities(self):
        source = REGISTERED_SOURCES["eia"]
        payload = rss(entry("/todayinenergy/detail.php?id=68504")).decode()
        payload = payload.replace("Fictional company announcement", "El Niño and energy demand")
        header = '<?xml version="1.0" encoding="ISO-8859-1"?>'
        item, = parse_feed((header + payload).encode("iso-8859-1"), source, fetched_at=NOW)
        self.assertEqual(item.title, "El Niño and energy demand")
        with self.assertRaisesRegex(ValueError, "unsupported XML declaration"):
            parse_feed((header + '<!DOCTYPE rss [<!ENTITY title "test">]>' + payload).encode("iso-8859-1"),
                       source, fetched_at=NOW)

    def test_world_news_requires_first_party_release_url_and_publication_time(self):
        releases = (
            ("unpress", "https://press.un.org/en/2026/sc16518.doc.htm", "/en/blog/sc16518"),
            ("eucommission", "https://ec.europa.eu/commission/presscorner/detail/en/ip_26_2564", "/commission/faq"),
            ("bea", "https://www.bea.gov/news/2026/activities-us-multinational-enterprises-2024", "/data/example"),
        )
        for slug, canonical, invalid in releases:
            with self.subTest(slug=slug):
                item, = parse_feed(rss(
                    entry(canonical),
                    entry(invalid),
                    entry(canonical + "-future", "Tue, 24 Nov 2026 12:00:00 GMT"),
                    entry("https://unexpected.example/news/announcement"),
                ), REGISTERED_SOURCES[slug], fetched_at=NOW)
                self.assertEqual((item.source, item.url), (slug, canonical))


class FetchOfficialFeedTests(unittest.IsolatedAsyncioTestCase):
    async def test_energy_department_cannot_mask_an_eia_refusal_or_redirect(self):
        eia, doe = REGISTERED_SOURCES["eia"], REGISTERED_SOURCES["doe"]
        session = Session({eia.feed_url: Response(403), doe.feed_url: Response(200, rss(
            entry("https://www.energy.gov/articles/independent-update"),
            entry("https://elsewhere.test/articles/unverified"),
        ))})
        client = cast(ClientSession, session)
        with patch("official_news.time.time", return_value=NOW):
            items, health = await fetch_official_news(client, sources=(eia, doe))
        self.assertEqual(health, {"eia": "http_403", "doe": "ok"})
        self.assertEqual([(i.source, i.publisher) for i in items], [("doe", doe.publisher)])
        state = source_transport_status(client, as_of=NOW + 20)
        self.assertEqual(state["doe"]["publication_age_seconds"], NOW + 20 - items[0].published_at)
        self.assertEqual(state["eia"]["consecutive_failures"], 1)
        self.assertEqual(state["eia"]["retry_at"], NOW + 300)
        with patch("official_news.time.time", return_value=NOW + 25):
            self.assertEqual(await fetch_official_news(client, sources=(eia,)), ([], {"eia": "http_403_cooldown"}))
        self.assertEqual(len(session.calls), 2)
        session.responses[eia.feed_url] = Response(200, rss(entry("/todayinenergy/detail.php?id=12345")))
        with patch("official_news.time.time", return_value=NOW + 300):
            _, health = await fetch_official_news(client, sources=(eia,))
        self.assertEqual(health, {"eia": "ok"})
        recovered = source_transport_status(client, as_of=NOW + 300)["eia"]
        self.assertIsNone(recovered["retry_at"])
        self.assertEqual(recovered["consecutive_failures"], 0)

    async def test_publisher_release_id_deduplicates_two_verified_feed_transports(self):
        alternate = replace(NVIDIA, feed_url=f"https://{NVIDIA.article_host}/another-feed.rss")
        first = entry().replace("</item>", "<guid isPermaLink='false'>release-42</guid></item>")
        second = entry(NVIDIA.path_prefix + "alternate-release-url").replace(
            "</item>", "<guid isPermaLink='false'>release-42</guid></item>",
        )
        session = Session({NVIDIA.feed_url: Response(200, rss(first)),
                           alternate.feed_url: Response(200, rss(second))})
        with patch("official_news.time.time", return_value=NOW):
            items, health = await fetch_official_news(cast(ClientSession, session), sources=(NVIDIA, alternate))
        self.assertEqual(health, {"nvidia": "ok"})
        self.assertEqual(len(items), 1)
        self.assertEqual(len(session.calls), 2)

    async def test_un_accepts_bounded_gzip_and_still_requires_official_dated_article(self):
        unpress = REGISTERED_SOURCES["unpress"]
        good = "/en/2026/sc16518.doc.htm"
        body = gzip.compress(rss(entry(good), entry("https://unknown.invalid/en/2026/fake.doc.htm")))
        session = Session({unpress.feed_url: Response(200, body, {
            "Content-Encoding": "gzip", "Content-Length": str(len(body)),
        })})
        with patch("official_news.time.time", return_value=NOW):
            items, health = await fetch_official_news(cast(ClientSession, session), sources=(unpress,))
        self.assertEqual(health, {"unpress": "ok"})
        self.assertEqual([item.url for item in items], [f"https://press.un.org{good}"])
        self.assertFalse(session.calls[0][1]["auto_decompress"])

    async def test_incomplete_or_extra_gzip_stream_and_length_mismatch_cannot_confirm_news(self):
        payload = gzip.compress(rss(entry()))
        responses = (
            Response(200, payload[:-3], {"Content-Encoding": "gzip"}),
            Response(200, payload + gzip.compress(b"extra"), {"Content-Encoding": "gzip"}),
            Response(200, payload + b"extra", {"Content-Encoding": "gzip"}),
            Response(200, payload, {"Content-Encoding": "gzip", "Content-Length": str(len(payload) + 1)}),
        )
        for response in responses:
            with self.subTest(response=response):
                session = Session({NVIDIA.feed_url: response})
                items, health = await fetch_official_news(cast(ClientSession, session), sources=(NVIDIA,))
                self.assertEqual(items, [])
                self.assertEqual(health, {"nvidia": "invalid_feed"})

    async def test_compressed_limit_counts_decoded_and_wire_bytes_separately(self):
        packed = gzip.compress(rss(entry(description="x" * 4096)))
        self.assertLess(len(packed), 512)
        responses = (
            Response(200, packed, {"Content-Encoding": "gzip"}),
            Response(200, b"x" * 513, {"Content-Encoding": "gzip"}),
            Response(200, b"ignored", {"Content-Encoding": "gzip", "Content-Length": "513"}),
        )
        with patch("official_news.MAX_FEED_BYTES", 512):
            for response in responses:
                session = Session({NVIDIA.feed_url: response})
                items, health = await fetch_official_news(cast(ClientSession, session), sources=(NVIDIA,))
                self.assertEqual(items, [])
                self.assertEqual(health, {"nvidia": "too_large"})

    async def test_feed_failure_isolated_and_redirect_not_followed(self):
        session = Session({
            NVIDIA.feed_url: Response(200, rss(entry())),
            FED.feed_url: Response(302, headers={"Location": "https://other.invalid/feed"}),
        })
        with patch("official_news.time.time", return_value=NOW):
            items, health = await fetch_official_news(cast(ClientSession, session), sources=(NVIDIA, FED))
        self.assertEqual([item.source for item in items], ["nvidia"])
        self.assertEqual(health, {"nvidia": "ok", "fed": "http_302"})
        self.assertEqual({url for url, _ in session.calls}, {NVIDIA.feed_url, FED.feed_url})
        self.assertTrue(all(options["allow_redirects"] is False for _, options in session.calls))

    async def test_source_health_reports_last_verified_feed_after_failure(self):
        session = Session({NVIDIA.feed_url: Response(200, rss(entry()))})
        client = cast(ClientSession, session)
        with patch("official_news.time.time", return_value=NOW):
            await fetch_official_news(client, sources=(NVIDIA,))
        session.responses[NVIDIA.feed_url] = Response(503)
        await fetch_official_news(client, sources=(NVIDIA,))
        state = source_transport_status(client, as_of=NOW + 23)["nvidia"]
        self.assertIsNone(state["transport"])
        self.assertEqual(state["last_verified_transport"], "primary_rss")
        self.assertEqual(state["primary_status"], "http_503")
        self.assertEqual(state["last_verified_at"], NOW)
        self.assertEqual(state["verification_age_seconds"], 23)

    async def test_oversize_body_and_invalid_xml_get_health_errors(self):
        session = Session({NVIDIA.feed_url: Response(200, b"x" * 65), FED.feed_url: Response(200, b"<html/>")})
        with patch("official_news.MAX_FEED_BYTES", 64):
            items, health = await fetch_official_news(cast(ClientSession, session), sources=(NVIDIA, FED))
        self.assertEqual(items, [])
        self.assertEqual(health, {"nvidia": "too_large", "fed": "invalid_feed"})

    async def test_missing_provenance_and_unavailable_sources_keep_other_sources_working(self):
        sec = REGISTERED_SOURCES["sec"]
        boe = REGISTERED_SOURCES["boe"]
        boj = REGISTERED_SOURCES["boj"]
        session = Session({
            sec.feed_url: Response(200, rss(entry("/newsroom/press-releases/2026-example"))),
            boe.feed_url: Response(503),
            boj.feed_url: Response(200, rss(entry("/en/mopo/mpmdeci/example.pdf", published=""))),
        })
        with patch("official_news.time.time", return_value=NOW):
            items, health = await fetch_official_news(cast(ClientSession, session), sources=(sec, boe, boj))
        self.assertEqual([item.source for item in items], ["sec"])
        self.assertEqual(health, {"sec": "ok", "boe": "http_503", "boj": "no_verified_items"})

    async def test_european_publishers_use_a_verifying_tls_context(self):
        ecb = REGISTERED_SOURCES["ecb"]
        commission = REGISTERED_SOURCES["eucommission"]
        session = Session({
            ecb.feed_url: Response(200, rss(entry("/press/pr/example.en.html"))),
            commission.feed_url: Response(200, rss(entry("/commission/presscorner/detail/en/ip_26_2564"))),
        })
        with patch("official_news.time.time", return_value=NOW):
            items, health = await fetch_official_news(cast(ClientSession, session), sources=(ecb, commission))
        self.assertEqual({item.source for item in items}, {"ecb", "eucommission"})
        self.assertEqual(health, {"ecb": "ok", "eucommission": "ok"})
        for _, options in session.calls:
            self.assertEqual(options["ssl"].verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(options["ssl"].check_hostname)
            self.assertFalse(options["allow_redirects"])
