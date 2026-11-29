import unittest
from datetime import UTC, datetime
from typing import cast
from unittest.mock import AsyncMock, patch

from aiohttp import ClientSession

from official_bls import LaborRelease, _pdf, document_path, read_release_header
from official_news import SOURCES, _fetch_verified_source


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
