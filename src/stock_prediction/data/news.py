"""Finance news from public RSS feeds, stored as they are.

A feed holds only its newest items, so what we do not store today is lost. Which stock an item is
about is decided when reading, because that rule will change. One file per day of publication in
Vietnam, one row per article.
"""

import html
import logging
import re
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import pandas as pd
import pandera.pandas as pa
import yaml
from defusedxml import ElementTree
from pyarrow.fs import (  # type: ignore[import-untyped]
    FileSystem,
    FileType,
    LocalFileSystem,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from stock_prediction.data.sources import VN_TZ, _is_transient
from stock_prediction.online import open_source, read_table

logger = logging.getLogger(__name__)

MAX_PARALLEL_SITES = 3
# The largest feed has about 100 kB
MAX_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 3
TIMEOUT = 30
USER_AGENT = "Mozilla/5.0 (compatible; rss-reader)"
# Clocks differ a little; an item further ahead than this has a wrong date
MAX_AHEAD = timedelta(hours=1)
# A site can change the date of an article, which must not store it again under the new day
RECENT_DAYS = 7
COLUMNS = ["url", "source", "title", "summary", "published_at", "fetched_at"]
_TAG = re.compile(
    r"""<!--.*?-->|</?([a-z][a-z0-9]*)(?:"[^"]*"|'[^']*'|[^'"<>])*>""", re.DOTALL | re.IGNORECASE
)
# These can stand inside a word; any other tag separates two words
_INLINE = {"a", "b", "em", "font", "i", "span", "strong", "sub", "sup", "u"}


class NewsError(Exception):
    """The list of feeds, a feed or a day's table cannot be used."""


@dataclass(frozen=True)
class Feed:
    source: str
    url: str


@dataclass(frozen=True)
class Item:
    url: str
    source: str
    title: str
    summary: str
    published_at: datetime


def load_feeds(path: Path) -> list[Feed]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as error:
        # The message of a YAML error has several lines
        raise NewsError(f"cannot read {path}: {' '.join(str(error).split())}") from error
    entries = raw.get("feeds") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise NewsError(f"{path}: feeds must be a list with at least one feed")
    feeds: list[Feed] = []
    for entry in entries:
        source, url = (
            (entry.get("source"), entry.get("url")) if isinstance(entry, dict) else (None, None)
        )
        if not isinstance(source, str) or not source or not isinstance(url, str):
            raise NewsError(f"{path}: a feed needs a source and a url, not {entry}")
        if not url.startswith("https://") or _site(url) is None:
            raise NewsError(f"{path}: not an https address: {url}")
        feeds.append(Feed(source, url))
    twice = sorted(url for url, count in Counter(feed.url for feed in feeds).items() if count > 1)
    if twice:
        raise NewsError(f"{path}: more than once: {', '.join(twice)}")
    return feeds


def parse(xml: bytes, source: str) -> list[Item]:
    """The usable items of one feed, in its order."""
    try:
        root = ElementTree.fromstring(xml)
    except (ElementTree.ParseError, ValueError, LookupError) as error:
        # ValueError includes what defusedxml refuses, LookupError is an unknown encoding
        raise NewsError(f"not a readable feed: {error!r}") from error
    items: list[Item] = []
    total = 0
    for element in root.iter("item"):
        total += 1
        url = _address(element.findtext("link") or "")
        title = _plain(element.findtext("title") or "")
        published_at = _moment(element.findtext("pubDate") or "")
        if url is None or not title or published_at is None:
            continue
        summary = _plain(element.findtext("description") or "")
        items.append(Item(url, source, title, summary, published_at))
    if left_out := total - len(items):
        logger.warning(
            "%s, %s: left out %d of %d items without a url, a title or a readable date",
            source,
            _plain(root.findtext("channel/title") or "") or "no name",
            left_out,
            total,
        )
    return items


def _site(url: str) -> str | None:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return None
    return host.removeprefix("www.") if host else None


def _address(link: str) -> str | None:
    """One address per article, however a feed writes it."""
    link = link.strip()
    site = _site(link)
    if site is None:
        return None
    parts = urlsplit(link)
    if parts.scheme not in {"http", "https"}:
        return None
    return urlunsplit(("https", site, parts.path, "", ""))


def _plain(text: str) -> str:
    def replacement(tag: re.Match[str]) -> str:
        return "" if (tag.group(1) or "").lower() in _INLINE else " "

    return " ".join(html.unescape(_TAG.sub(replacement, text)).split())


def _moment(text: str) -> datetime | None:
    try:
        moment = parsedate_to_datetime(text)
        # Without an offset the moment is unknown
        return None if moment.tzinfo is None else moment.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


@retry(
    retry=retry_if_exception(_is_transient),
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=20),
    reraise=True,
)
def fetch(client: httpx.Client, url: str) -> bytes:
    request = client.build_request("GET", url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    for _ in range(MAX_REDIRECTS + 1):
        response = client.send(request, stream=True, follow_redirects=False)
        try:
            if response.next_request is None:
                response.raise_for_status()
                return _body(response)
            request = response.next_request
        finally:
            response.close()
        if request.url.scheme != "https" or _site(str(request.url)) != _site(url):
            raise NewsError(f"redirected to {request.url}")
    raise NewsError(f"more than {MAX_REDIRECTS} redirects")


def _body(response: httpx.Response) -> bytes:
    body = bytearray()
    for chunk in response.iter_bytes():
        body += chunk
        if len(body) > MAX_BYTES:
            raise NewsError(f"larger than {MAX_BYTES} bytes")
    return bytes(body)


def save(destination: str, feeds: Sequence[Feed], client: httpx.Client, now: datetime) -> None:
    """Add the items that are not stored yet to the file of their day.

    A stored row never changes, so fetched_at says when we first saw the article. A source that
    gave nothing fails the run, but only after the items of the others are stored.
    """
    filesystem, root = open_source(destination)
    items = _collect(feeds, client, now)
    read = Counter(item.source for item in items)
    # The same article is often in several feeds of a site; the first one counts
    unique = list({item.url: item for item in reversed(items)}.values())
    added, written = _store(filesystem, root, unique, now)
    sources = list(dict.fromkeys(feed.source for feed in feeds))
    for source in sources:
        logger.info(
            "%s: %d items read, %d new, %d files written",
            source,
            read[source],
            added[source],
            written[source],
        )
    if silent := [source for source in sources if not read[source]]:
        raise NewsError(f"no usable item from any feed of {', '.join(silent)}")


def _collect(feeds: Sequence[Feed], client: httpx.Client, now: datetime) -> list[Item]:
    """The items of every feed that works; one site is never asked twice at the same time."""
    sites: dict[str | None, list[Feed]] = {}
    for feed in feeds:
        sites.setdefault(_site(feed.url), []).append(feed)

    def one(of_site: list[Feed]) -> list[Item]:
        return [item for feed in of_site for item in _read(feed, client, now)]

    with ThreadPoolExecutor(MAX_PARALLEL_SITES) as pool:
        return [item for items in pool.map(one, sites.values()) for item in items]


def _read(feed: Feed, client: httpx.Client, now: datetime) -> list[Item]:
    try:
        items = parse(fetch(client, feed.url), feed.source)
    except (httpx.HTTPError, httpx.InvalidURL, NewsError) as error:
        # Some errors have a second line, and a timeout can have no text at all
        reason = (str(error) or repr(error)).partition("\n")[0]
        logger.warning("%s: nothing from %s: %s", feed.source, feed.url, reason)
        return []
    kept: list[Item] = []
    for item in items:
        if item.published_at > now + MAX_AHEAD:
            logger.warning("not stored: %s is from the future, %s", item.url, item.published_at)
        else:
            kept.append(item)
    return kept


def _store(
    filesystem: FileSystem, root: str, items: Sequence[Item], now: datetime
) -> tuple[Counter[str], Counter[str]]:
    """New items and files written, per source."""
    today = now.astimezone(VN_TZ).date()
    recent = {today - timedelta(days=back) for back in range(RECENT_DAYS)}
    held = _held(filesystem, root, sorted(recent | {_day(item) for item in items}))
    known = {url for table in held.values() for url in table["url"]}
    new: dict[date, list[Item]] = {}
    for item in items:
        if item.url not in known:
            new.setdefault(_day(item), []).append(item)
    if new and isinstance(filesystem, LocalFileSystem):
        Path(root).mkdir(parents=True, exist_ok=True)
    added: Counter[str] = Counter()
    written: Counter[str] = Counter()
    for day, of_day in sorted(new.items()):
        table = _table(of_day, now)
        if day in held:
            table = pd.concat([held[day], table], ignore_index=True)
        table = table.sort_values(["published_at", "url"], ignore_index=True)
        check(table, day).to_parquet(_path(root, day), filesystem=filesystem, index=False)
        added.update(item.source for item in of_day)
        written.update({item.source for item in of_day})
    return added, written


def _day(item: Item) -> date:
    return item.published_at.astimezone(VN_TZ).date()


def _path(root: str, day: date) -> str:
    return f"{root}/{day.isoformat()}.parquet"


def _held(filesystem: FileSystem, root: str, days: Sequence[date]) -> dict[date, pd.DataFrame]:
    infos = filesystem.get_file_info([_path(root, day) for day in days])
    return {
        day: read_table(filesystem, info.path, day)
        for day, info in zip(days, infos, strict=True)
        if info.type == FileType.File
    }


def _table(items: Sequence[Item], now: datetime) -> pd.DataFrame:
    table = pd.DataFrame([asdict(item) for item in items])
    table["fetched_at"] = pd.Timestamp(now.astimezone(UTC))
    for name in ("published_at", "fetched_at"):
        table[name] = table[name].astype("datetime64[us, UTC]")
    return table[COLUMNS]


def _not_ahead(table: pd.DataFrame) -> pd.Series:
    matched: pd.Series = table["published_at"] <= table["fetched_at"] + MAX_AHEAD
    return matched


_SCHEMA = pa.DataFrameSchema(
    {
        "url": pa.Column(str, pa.Check.str_startswith("https://")),
        "source": pa.Column(str),
        "title": pa.Column(str, pa.Check.str_length(min_value=1)),
        "summary": pa.Column(str),
        "published_at": pa.Column("datetime64[us, UTC]"),
        "fetched_at": pa.Column("datetime64[us, UTC]"),
    },
    checks=pa.Check(_not_ahead, name="not_from_the_future"),
    strict=True,
    coerce=False,
    unique=["url"],
)


def check(table: pd.DataFrame, day: date) -> pd.DataFrame:
    """Return the table unchanged if it may be written, otherwise raise."""
    try:
        checked: pd.DataFrame = _SCHEMA.validate(table, lazy=True)
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases
        broken = sorted({f"{c} {k}" for c, k in zip(cases["column"], cases["check"], strict=True)})
        raise NewsError(f"{day}: {', '.join(broken)}") from error
    return checked
