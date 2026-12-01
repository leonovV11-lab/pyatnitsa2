"""Read verified BLS CPI releases from the U.S. Department of Labor archive."""

import asyncio
import re
import time
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from html.parser import HTMLParser
from io import BytesIO
from weakref import WeakKeyDictionary
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp
from pypdf import PdfReader
from pypdf.errors import PyPdfError

_ORIGIN = "https://www.dol.gov"
_ARCHIVE = "/newsroom/economicdata"
_CPI_PATH = re.compile(r"/newsroom/economicdata/cpi_([0-9]{8})\.pdf")
_EMBARGO = re.compile(
    r"embargoed until\s+(?:USDL-\d{2,4}-\d{3,6}\s+)?(\d{1,2}):(\d{2})\s+([ap])\.?m\.?\s*\(ET\)\s+"
    r"[A-Za-z]+,\s+([A-Za-z]+)\s+(\d{1,2}),\s+(\d{4})",
    re.IGNORECASE,
)
_HEADLINE = re.compile(r"CONSUMER PRICE INDEX\s*[-–—]\s*([A-Za-z]+)\s+(\d{4})", re.IGNORECASE)
_MAX_BYTES = 2 * 1024 * 1024
_CACHE_SECONDS = 12 * 3600
_RECHECK_SECONDS = 90
_MAX_CACHE_AGE = 180
_RANGE_BYTES = 10_000
_MAX_RANGE_BYTES = 960_000
_CONTENT_RANGE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)")


@dataclass(frozen=True)
class LaborRelease:
    url: str
    headline: str
    published_at: float
    revision: str
    verified_at: float | None = None


class _CpiLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.matches: dict[datetime, str] = {}

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href") or ""
        if match := _CPI_PATH.fullmatch(href.removeprefix(_ORIGIN)):
            try:
                date = datetime.strptime(match[1], "%m%d%Y")
            except ValueError:
                return
            self.matches[date] = match[0]


def document_path(html: str) -> str | None:
    parser = _CpiLinks()
    parser.feed(html)
    return parser.matches[max(parser.matches)] if parser.matches else None


def read_release_header(page: str, path: str, *, as_of: float) -> LaborRelease:
    text = " ".join(page.split())
    contact = re.search(r"\bPressOffice@bls\.gov\b", text, re.IGNORECASE)
    if "BUREAU OF LABOR STATISTICS" not in text.upper() or contact is None:
        raise ValueError("Expected a first-party BLS release")
    stamp, headline, name = _EMBARGO.search(text), _HEADLINE.search(text), _CPI_PATH.fullmatch(path)
    if stamp is None or headline is None or name is None or not re.search(r"\bUSDL-\d{2,4}-\d{3,6}\b", text):
        raise ValueError("Missing BLS release metadata")
    hour, minute = int(stamp[1]), int(stamp[2])
    if not 1 <= hour <= 12 or not 0 <= minute < 60:
        raise ValueError("Invalid BLS release time")
    date = datetime.strptime(f"{stamp[4]} {stamp[5]} {stamp[6]}", "%B %d %Y")
    if date != datetime.strptime(name[1], "%m%d%Y"):
        raise ValueError("Archive date does not match the release")
    event_time = date.replace(
        hour=hour % 12 + (12 if stamp[3].casefold() == "p" else 0),
        minute=minute, tzinfo=ZoneInfo("America/New_York"),
    ).timestamp()
    if not 0 < event_time <= as_of:
        raise ValueError("BLS release is not yet public")
    return LaborRelease(
        _ORIGIN + path, f"Consumer Price Index — {headline[1].title()} {headline[2]}",
        event_time, sha256(text.encode("utf-8")).hexdigest(), verified_at=as_of,
    )


def _page(data: bytes) -> str:
    if not data.startswith(b"%PDF-"):
        raise ValueError("Expected a PDF release")
    reader = PdfReader(BytesIO(data), strict=True)
    if reader.is_encrypted:
        raise ValueError("Unexpected encrypted release")
    page = reader.pages[0]
    contents = page.get_contents()
    if contents is None or len(contents.get_data()) > _MAX_BYTES:
        raise ValueError("Invalid release page size")
    return page.extract_text()


async def _download(session: aiohttp.ClientSession, path: str, *, media: str) -> bytes:
    async with session.get(
        _ORIGIN + path, allow_redirects=False, auto_decompress=False, timeout=aiohttp.ClientTimeout(total=10),
        headers={"Accept-Encoding": "identity"},
    ) as response:
        if response.status != 200 or response.content_type != media or response.headers.get(
            "Content-Encoding", "identity",
        ).casefold() != "identity":
            raise ValueError("Unexpected Labor archive response")
        data = bytearray()
        async for chunk in response.content.iter_chunked(64 * 1024):
            data.extend(chunk)
            if len(data) > _MAX_BYTES:
                raise ValueError("Labor archive response exceeds size limit")
    return bytes(data)


async def _part(session: aiohttp.ClientSession, path: str, start: int, end: int, *, validator: str = ""):
    headers = {"Accept-Encoding": "identity", "Range": f"bytes={start}-{end}"}
    if validator:
        headers["If-Range"] = validator
    async with session.get(
        _ORIGIN + path, headers=headers, allow_redirects=False, auto_decompress=False,
        timeout=aiohttp.ClientTimeout(total=6),
    ) as response:
        span = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
        etag = response.headers.get("ETag", "")
        if (response.status != 206 or response.content_type != "application/pdf" or span is None
                or not etag.startswith('"') or (validator and etag != validator)
                or response.headers.get("Content-Encoding", "identity").casefold() != "identity"):
            raise ValueError("Unverified partial CPI document")
        left, right, total = map(int, span.groups())
        if (left, right) != (start, min(end, total - 1)) or not 0 < total <= _MAX_RANGE_BYTES:
            raise ValueError("Unexpected part of the CPI document")
        data = bytearray()
        async for chunk in response.content.iter_chunked(_RANGE_BYTES):
            data.extend(chunk)
            if len(data) > right - left + 1:
                raise ValueError("CPI part exceeds its declared range")
        if len(data) != right - left + 1:
            raise ValueError("CPI document part is truncated")
        return total, etag, bytes(data)


async def _pdf(session: aiohttp.ClientSession, path: str) -> bytes:
    try:
        return await _download(session, path, media="application/pdf")
    except (TimeoutError, aiohttp.ClientPayloadError):
        pass
    async with asyncio.timeout(18):
        total, tag, first = await _part(session, path, 0, _RANGE_BYTES - 1)
        slots = asyncio.Semaphore(4)

        async def more(start: int) -> bytes:
            async with slots:
                size, _, data = await _part(session, path, start, min(start + _RANGE_BYTES, total) - 1, validator=tag)
            if size != total:
                raise ValueError("CPI document changed during download")
            return data

        async with asyncio.TaskGroup() as group:
            parts = [group.create_task(more(start)) for start in range(_RANGE_BYTES, total, _RANGE_BYTES)]
        return first + b"".join(part.result() for part in parts)


_recent: dict[str, tuple[float, LaborRelease]] = {}


async def fetch_labor_cpi(session: aiohttp.ClientSession) -> LaborRelease | None:
    try:
        archive = await _download(session, _ARCHIVE, media="text/html")
        if (path := document_path(archive.decode("utf-8"))) is None:
            return None
        now = time.time()
        if (saved := _recent.get(path)) is not None and 0 <= now - saved[0] < _CACHE_SECONDS:
            return saved[1]
        body = await _pdf(session, path)
        release = read_release_header(await asyncio.to_thread(_page, body), path, as_of=time.time())
        _recent.clear()
        _recent[path] = (now, release)
        return release
    except (aiohttp.ClientError, OSError, TimeoutError, ValueError, PyPdfError, IndexError, ZoneInfoNotFoundError,
            ExceptionGroup):
        return None


@dataclass
class _ArchivePoll:
    pending: asyncio.Task[LaborRelease | None] | None = None
    last_started: float = -_RECHECK_SECONDS
    last_verified: float = 0
    last: LaborRelease | None = None


_archives: WeakKeyDictionary[aiohttp.ClientSession, _ArchivePoll] = WeakKeyDictionary()


def cached_labor_cpi(session: aiohttp.ClientSession) -> LaborRelease | None:
    """Refresh the alternate archive without blocking the live market scan."""
    state = _archives.setdefault(session, _ArchivePoll())
    now = time.monotonic()
    pending = state.pending
    if pending is not None and pending.done():
        release = pending.result() if not pending.cancelled() and pending.exception() is None else None
        if release is not None:
            state.last = release
            # A healthy archive check confirms its current document path. The
            # release retains the actual time its PDF contents were verified.
            state.last_verified = now
        state.pending = None
    if state.pending is None and now - state.last_started >= _RECHECK_SECONDS:
        state.last_started = now
        state.pending = asyncio.create_task(fetch_labor_cpi(session))
    return state.last if now - state.last_verified < _MAX_CACHE_AGE else None
