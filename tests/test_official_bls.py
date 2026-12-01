import asyncio
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import ClientSession

from official_bls import (
    _MAX_CACHE_AGE,
    _RECHECK_SECONDS,
    LaborRelease,
    _pdf,
    cached_labor_cpi,
    document_path,
    fetch_labor_cpi,
    read_release_header,
)
from official_news import (
    SOURCES,
    _fetch_verified_source,
    fetch_official_news,
    source_transport_status,
)


class LaborArchiveTests(unittest.TestCase):
    def test_archive_selects_only_the_newest_official_cpi_document(self):
        html = '''
            <a href="/newsroom/economicdata/cpi_10142026.pdf">CPI</a>
            <a href="https://example.org/newsroom/economicdata/cpi_12312026.pdf">CPI</a>
            <a href="/newsroom/economicdata/cpi_11102026.pdf">CPI</a>
            <a href="/newsroom/economicdata/cpi_99992026.pdf">CPI</a>
        '''
        self.assertEqual(document_path(html), "/newsroom/economicdata/cpi_11102026.pdf")

    def test_fallback_uses_release_time_from_original_bls_header(self):
        published = datetime(2026, 11, 10, 13, 30, tzinfo=UTC).timestamp()
        page = '''BUREAU OF LABOR STATISTICS
        For inquiries: PressOffice@bls.gov
        Embargoed until USDL-26-1685
        8:30 a.m. (ET) Tuesday, November 10, 2026
        CONSUMER PRICE INDEX – OCTOBER 2026
        '''
        path = "/newsroom/economicdata/cpi_11102026.pdf"
        event = read_release_header(page, path, as_of=published + 1)
        self.assertEqual(event.published_at, published)
        self.assertEqual(event.headline, "Consumer Price Index — October 2026")
        with self.assertRaises(ValueError):
            read_release_header(page, path, as_of=published - 1)
        with self.assertRaises(ValueError):
            read_release_header(page, "/newsroom/economicdata/cpi_11112026.pdf", as_of=published + 1)


class LaborFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_archive_refresh_cannot_renew_verified_cache_age(self):
        class Session:
            pass

        path = "/newsroom/economicdata/cpi_11102026.pdf"
        client = cast(ClientSession, Session())
        published = datetime(2026, 11, 10, 13, 30, tzinfo=UTC).timestamp()
        release = LaborRelease("https://www.dol.gov" + path, "Consumer Price Index", published, "verified",
                               verified_at=published + 1)
        monotonic = Mock(return_value=0.0)
        fetch = AsyncMock(return_value=release)
        with (
            patch("official_bls.time", SimpleNamespace(monotonic=monotonic)),
            patch("official_bls.fetch_labor_cpi", new=fetch),
        ):
            self.assertIsNone(cached_labor_cpi(client))
            await asyncio.sleep(0)
            self.assertIs(cached_labor_cpi(client), release)
            fetch.return_value = None
            monotonic.return_value = _RECHECK_SECONDS
            self.assertIs(cached_labor_cpi(client), release)
            await asyncio.sleep(0)
            monotonic.return_value = _MAX_CACHE_AGE
            self.assertIsNone(cached_labor_cpi(client))
            await asyncio.sleep(0)

    async def test_healthy_archive_recheck_keeps_pdf_verification_time(self):
        path = "/newsroom/economicdata/cpi_11102026.pdf"
        client = cast(ClientSession, object())
        published = datetime(2026, 11, 10, 13, 30, tzinfo=UTC).timestamp()
        wall = Mock(return_value=published + 10)
        document = """BUREAU OF LABOR STATISTICS
        For inquiries: PressOffice@bls.gov
        Embargoed until USDL-26-1685
        8:30 a.m. (ET) Tuesday, November 10, 2026
        CONSUMER PRICE INDEX – OCTOBER 2026
        """
        with (
            patch("official_bls._recent", {}),
            patch("official_bls.time", SimpleNamespace(time=wall)),
            patch("official_bls._download", new=AsyncMock(return_value=f'<a href="{path}">CPI</a>'.encode())),
            patch("official_bls._pdf", new=AsyncMock(return_value=b"test PDF")) as pdf,
            patch("official_bls._page", return_value=document),
        ):
            first = await fetch_labor_cpi(client)
            wall.return_value = published + 20
            second = await fetch_labor_cpi(client)
        assert first is not None
        self.assertEqual((first.published_at, first.verified_at), (published, published + 10))
        self.assertIs(second, first)
        pdf.assert_awaited_once_with(client, path)

    async def test_public_pdf_parts_are_assembled_only_for_same_etag(self):
        path = "/newsroom/economicdata/cpi_11102026.pdf"
        session = cast(ClientSession, object())
        with (
            patch("official_bls._RANGE_BYTES", 4),
            patch("official_bls._download", new=AsyncMock(side_effect=TimeoutError)),
            patch("official_bls._part", new=AsyncMock(side_effect=[
                (8, '"tag"', b"%PDF"),
                (8, '"tag"', b"data"),
            ])) as part,
        ):
            self.assertEqual(await _pdf(session, path), b"%PDFdata")
        part.assert_any_await(session, path, 4, 7, validator='"tag"')

    async def test_primary_403_can_use_verified_archive_without_changing_release_time(self):
        source = next(source for source in SOURCES if source.slug == "bls")
        published = datetime(2026, 11, 10, 13, 30, tzinfo=UTC).timestamp()
        release = LaborRelease("https://www.dol.gov/newsroom/economicdata/cpi_11102026.pdf",
                               "Consumer Price Index — October 2026", published, "verified")
        with (
            patch("official_news._fetch_feed", new=AsyncMock(return_value=([], "http_403"))),
            patch("official_news.cached_labor_cpi", return_value=release),
        ):
            items, health = await _fetch_verified_source(cast(ClientSession, object()), source)
        self.assertEqual(health, "ok")
        self.assertEqual([(item.source, item.published_at) for item in items], [("bls", published)])
        self.assertEqual(items[0].url, release.url)

    async def test_cached_archive_retains_verified_time_and_primary_failure_status(self):
        class Session:
            pass

        source = next(source for source in SOURCES if source.slug == "bls")
        published = datetime(2026, 11, 10, 13, 30, tzinfo=UTC).timestamp()
        release = LaborRelease("https://www.dol.gov/newsroom/economicdata/cpi_11102026.pdf",
                               "Consumer Price Index — October 2026", published, "verified",
                               verified_at=published + 10)
        client = cast(ClientSession, Session())
        with (
            patch("official_news.time.time", return_value=published + 50),
            patch("official_news._fetch_feed", new=AsyncMock(return_value=([], "http_403"))),
            patch("official_news.cached_labor_cpi", return_value=release),
        ):
            items, health = await fetch_official_news(client, sources=(source,))
        self.assertEqual(health, {"bls": "ok"})
        self.assertEqual(items[0].published_at, published)
        self.assertEqual(items[0].fetched_at, published + 50)
        state = source_transport_status(client, as_of=published + 80)["bls"]
        self.assertEqual(state["transport"], "dol_pdf_archive")
        self.assertEqual(state["primary_status"], "http_403")
        self.assertEqual(state["last_verified_at"], published + 10)
        self.assertEqual(state["verification_age_seconds"], 70)
