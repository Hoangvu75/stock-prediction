import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta, tzinfo
from email.utils import format_datetime
from pathlib import Path
from xml.sax.saxutils import escape

import httpx
import pandas as pd
import pytest

from stock_prediction import cli
from stock_prediction.data import news
from stock_prediction.data.news import (
    COLUMNS,
    MAX_BYTES,
    USER_AGENT,
    Feed,
    NewsError,
    fetch,
    load_feeds,
    parse,
    save,
)
from stock_prediction.data.sources import VN_TZ

REAL = Path(__file__).parents[1] / "config" / "news.yaml"
NOW = datetime(2026, 12, 28, 19, 0, tzinfo=VN_TZ)
NOON = datetime(2026, 12, 28, 12, 0, tzinfo=VN_TZ)
ALPHA = "https://alpha.test/all.rss"
ALPHA_BANKS = "https://alpha.test/banks.rss"
BETA = "https://beta.test/all.rss"
FEEDS = [Feed("alpha", ALPHA), Feed("alpha", ALPHA_BANKS), Feed("beta", BETA)]


def item(
    link: str = "https://alpha.test/one.html",
    title: str = "Made-up title",
    description: str = "Made-up summary",
    published: datetime | str | None = NOON,
) -> str:
    if isinstance(published, datetime):
        published = format_datetime(published)
    date = "" if published is None else f"<pubDate>{published}</pubDate>"
    return (
        f"<item><title>{escape(title)}</title><link>{escape(link)}</link>"
        f"<description>{escape(description)}</description>{date}</item>"
    )


def rss(*items: str) -> bytes:
    body = "".join(items)
    return f'<rss version="2.0"><channel><title>Made up</title>{body}</channel></rss>'.encode()


def client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def answering(bodies: Mapping[str, bytes | int]) -> httpx.Client:
    """A site per address: a body, or the status of an error. Any other address is a 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = bodies.get(str(request.url), 404)
        if isinstance(body, int):
            return httpx.Response(body)
        return httpx.Response(200, content=body)

    return client(handler)


def three(alpha: bytes | int, banks: bytes | int | None = None) -> httpx.Client:
    """The three feeds; beta always has one item of its own."""
    beta = rss(item("https://beta.test/own.html", "Beta's own"))
    return answering({ALPHA: alpha, ALPHA_BANKS: rss() if banks is None else banks, BETA: beta})


def stored(folder: Path, day: str = "2026-12-28") -> pd.DataFrame:
    return pd.read_parquet(folder / f"{day}.parquet")


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch.retry, "sleep", lambda _: None)


def test_parse_maps_every_field() -> None:
    [found] = parse(rss(item(title=" Two\n words ")), "alpha")

    assert found.url == "https://alpha.test/one.html"
    assert found.source == "alpha"
    assert found.title == "Two words"
    assert found.summary == "Made-up summary"
    assert found.published_at == NOON
    assert found.published_at.tzinfo is UTC


@pytest.mark.parametrize(
    ("description", "summary"),
    [
        ("<img alt='' src='https://alpha.test/1.png'/>Profit   up\n5%", "Profit up 5%"),
        ('<a href="/x"><img src="/1.png?w=1&h=2"></a></br>Profit up', "Profit up"),
        ("<p>First.</p><p>Second<br>third.</p>", "First. Second third."),
        ("<b>AB</b>C&nbsp;&amp; D &quot;E&quot; &#7843;", 'ABC & D "E" ả'),
        ('<img alt="a > b" src="/1.png">Growth < 5% and > 3%', "Growth < 5% and > 3%"),
        ("&lt;b&gt; is a tag", "<b> is a tag"),
        ("<!-- not > this -->Text", "Text"),
        ("<a href='/x'><img src='/1.png'></a> ", ""),
        ("", ""),
    ],
)
def test_the_summary_is_plain_text(description: str, summary: str) -> None:
    [found] = parse(rss(item(description=description)), "alpha")

    assert found.summary == summary


def test_a_missing_description_gives_an_empty_summary() -> None:
    xml = rss(item().replace("<description>Made-up summary</description>", ""))

    assert parse(xml, "alpha")[0].summary == ""


def test_a_two_digit_year_is_read() -> None:
    [found] = parse(rss(item(published="Mon, 28 Dec 26 12:00:00 +0700")), "alpha")

    assert found.published_at == NOON


@pytest.mark.parametrize(
    "broken",
    [
        item(published=None),
        item(published=""),
        item(published="yesterday"),
        item(published="Mon, 28 Dec 2026 12:00:00"),
        item(title=" "),
        item(link=""),
        item(link="/one.html"),
        item(link="ftp://alpha.test/one.html"),
        item(link="https://[broken/one.html"),
    ],
)
def test_an_incomplete_item_is_left_out_and_counted(
    broken: str, caplog: pytest.LogCaptureFixture
) -> None:
    found = parse(rss(broken, item("https://alpha.test/two.html"), broken), "alpha")

    assert [kept.url for kept in found] == ["https://alpha.test/two.html"]
    assert len(caplog.records) == 1
    assert "alpha, Made up: left out 2 of 3 items" in caplog.text


@pytest.mark.parametrize("xml", [b"", b"<rss><channel>", b"not xml"])
def test_a_broken_feed_is_refused(xml: bytes) -> None:
    with pytest.raises(NewsError, match="not a readable feed"):
        parse(xml, "alpha")


def test_an_entity_bomb_is_refused() -> None:
    bomb = b"""<!DOCTYPE rss [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;">]>
        <rss><channel><item><title>&b;</title></item></channel></rss>"""

    with pytest.raises(NewsError, match="EntitiesForbidden"):
        parse(bomb, "alpha")


def test_fetch_says_nothing_about_this_project() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"body")

    assert fetch(client(handler), ALPHA) == b"body"
    assert seen[0].headers["User-Agent"] == USER_AGENT
    assert seen[0].extensions["timeout"]["read"] == news.TIMEOUT


@pytest.mark.parametrize(("status", "attempts"), [(503, 3), (429, 3), (404, 1)])
def test_fetch_tries_again_only_when_it_can_help(status: int, attempts: int) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status)

    with pytest.raises(httpx.HTTPStatusError):
        fetch(client(handler), ALPHA)
    assert len(seen) == attempts


def test_a_body_over_the_limit_is_refused() -> None:
    assert len(fetch(answering({ALPHA: b"x" * MAX_BYTES}), ALPHA)) == MAX_BYTES
    with pytest.raises(NewsError, match="larger than"):
        fetch(answering({ALPHA: b"x" * (MAX_BYTES + 1)}), ALPHA)


def redirecting(target: str) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == ALPHA:
            return httpx.Response(301, headers={"Location": target})
        return httpx.Response(200, content=b"moved")

    return client(handler)


@pytest.mark.parametrize("target", ["/new.rss", "https://www.alpha.test/new.rss"])
def test_a_redirect_to_the_same_site_is_followed(target: str) -> None:
    assert fetch(redirecting(target), ALPHA) == b"moved"


@pytest.mark.parametrize(
    "target",
    ["https://beta.test/all.rss", "http://alpha.test/new.rss", "https://alpha.test.beta.test/"],
)
def test_a_redirect_to_another_site_or_to_http_is_refused(target: str) -> None:
    with pytest.raises(NewsError, match="redirected to"):
        fetch(redirecting(target), ALPHA)


def test_an_endless_redirect_is_refused() -> None:
    with pytest.raises(NewsError, match="redirects"):
        fetch(redirecting(ALPHA), ALPHA)


def test_save_writes_sorted_rows_with_the_right_types(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    late = item("https://alpha.test/late.html", published=NOON + timedelta(hours=1))
    second = item("https://alpha.test/b.html")
    first = item("https://alpha.test/a.html")
    folder = tmp_path / "new" / "news"

    save(str(folder), FEEDS, three(rss(late, second, first)), NOW)

    table = stored(folder)
    assert list(table.columns) == COLUMNS
    assert list(table["url"]) == [
        "https://alpha.test/a.html",
        "https://alpha.test/b.html",
        "https://beta.test/own.html",
        "https://alpha.test/late.html",
    ]
    assert str(table["published_at"].dtype) == "datetime64[us, UTC]"
    assert str(table["fetched_at"].dtype) == "datetime64[us, UTC]"
    assert set(table["fetched_at"]) == {pd.Timestamp(NOW)}
    assert "alpha: 3 items read, 3 new, 1 files written" in caplog.text
    assert "beta: 1 items read, 1 new, 1 files written" in caplog.text


def test_the_same_article_is_one_row(tmp_path: Path) -> None:
    links = [
        "http://alpha.test/one.html",
        "https://alpha.test/one.html?utm_source=rss&utm_medium=x",
        "https://www.alpha.test/one.html#comments",
        "HTTPS://WWW.Alpha.test/one.html",
    ]

    save(str(tmp_path), FEEDS, three(rss(*map(item, links)), rss(item(links[0]))), NOW)

    urls = list(stored(tmp_path)["url"])
    assert urls == ["https://alpha.test/one.html", "https://beta.test/own.html"]


def test_an_item_goes_to_its_day_in_vietnam(tmp_path: Path) -> None:
    items = rss(
        item("https://alpha.test/a", published=datetime(2026, 12, 26, 23, 30, tzinfo=VN_TZ)),
        item("https://alpha.test/b", published=datetime(2026, 12, 27, 0, 30, tzinfo=VN_TZ)),
        item("https://alpha.test/c", published=datetime(2026, 12, 26, 17, 30, tzinfo=UTC)),
    )

    save(str(tmp_path), [FEEDS[0]], answering({ALPHA: items}), NOW)

    assert list(stored(tmp_path, "2026-12-26")["url"]) == ["https://alpha.test/a"]
    assert list(stored(tmp_path, "2026-12-27")["url"]) == [
        "https://alpha.test/b",
        "https://alpha.test/c",
    ]
    assert len(list(tmp_path.iterdir())) == 2


def test_a_second_run_with_the_same_items_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    save(str(tmp_path), FEEDS, three(rss(item())), NOW)

    def refuse(*_: object, **__: object) -> None:
        pytest.fail("wrote a file without new items")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", refuse)
    save(str(tmp_path), FEEDS, three(rss(item())), NOW + timedelta(hours=1))

    assert set(stored(tmp_path)["fetched_at"]) == {pd.Timestamp(NOW)}
    assert "alpha: 1 items read, 0 new, 0 files written" in caplog.text


def test_a_new_item_leaves_the_old_rows_as_they_are(tmp_path: Path) -> None:
    save(str(tmp_path), FEEDS, three(rss(item())), NOW)
    before = stored(tmp_path)
    later = NOW + timedelta(hours=1)
    new = item("https://alpha.test/new.html", published=NOON - timedelta(hours=1))

    save(str(tmp_path), FEEDS, three(rss(item(), new)), later)

    after = stored(tmp_path)
    is_new = after["url"] == "https://alpha.test/new.html"
    pd.testing.assert_frame_equal(after[~is_new].reset_index(drop=True), before)
    assert list(after.loc[is_new, "fetched_at"]) == [pd.Timestamp(later)]
    assert after["published_at"].is_monotonic_increasing


def test_a_stored_article_keeps_its_first_title_and_day(tmp_path: Path) -> None:
    old = item(published=NOON - timedelta(days=2))
    save(str(tmp_path), FEEDS, three(rss(old)), NOW)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert sorted(before) == ["2026-12-26.parquet", "2026-12-28.parquet"]

    # The site changed the title once, and once the date too
    renamed = item(title="Other title", published=NOON - timedelta(days=2))
    save(str(tmp_path), FEEDS, three(rss(renamed)), NOW)
    save(str(tmp_path), FEEDS, three(rss(item(title="Other title"))), NOW)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("broken", [404, 503, b"<rss>", b"x" * (MAX_BYTES + 1)])
def test_a_broken_feed_is_only_a_warning(
    broken: bytes | int, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    save(str(tmp_path), FEEDS, three(broken, rss(item())), NOW)

    assert len(stored(tmp_path)) == 2
    [warning] = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert f"alpha: nothing from {ALPHA}: " in warning.getMessage()
    assert "\n" not in warning.getMessage()


@pytest.mark.parametrize(("alpha", "banks"), [(404, b"<rss>"), (rss(), rss(item(title="")))])
def test_a_silent_source_fails_after_the_others_are_stored(
    alpha: bytes | int, banks: bytes, tmp_path: Path
) -> None:
    with pytest.raises(NewsError, match=r"no usable item from any feed of alpha$"):
        save(str(tmp_path), FEEDS, three(alpha, banks), NOW)

    assert list(stored(tmp_path)["url"]) == ["https://beta.test/own.html"]


def test_an_item_from_the_future_waits_for_a_later_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    near = item("https://alpha.test/near.html", published=NOW + timedelta(hours=1))
    far = item("https://alpha.test/far.html", published=NOW + timedelta(hours=1, seconds=1))

    save(str(tmp_path), FEEDS, three(rss(near, far)), NOW)

    assert "https://alpha.test/near.html" in set(stored(tmp_path)["url"])
    assert "https://alpha.test/far.html" not in set(stored(tmp_path)["url"])
    assert "not stored: https://alpha.test/far.html is from the future" in caplog.text

    save(str(tmp_path), FEEDS, three(rss(near, far)), NOW + timedelta(minutes=1))
    assert "https://alpha.test/far.html" in set(stored(tmp_path)["url"])


def feeds_file(folder: Path, text: str) -> Path:
    path = folder / "news.yaml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least one feed"),
        ("feeds: []", "at least one feed"),
        ("feeds: alpha", "at least one feed"),
        ("feeds: [alpha]", "needs a source and a url"),
        ("feeds: [{url: 'https://alpha.test/a'}]", "needs a source and a url"),
        ("feeds: [{source: alpha, url: 'http://alpha.test/a'}]", "not an https address"),
        ("feeds: [{source: alpha, url: 'https://'}]", "not an https address"),
        (
            "feeds: [{source: a, url: 'https://a.test/a'}, {source: b, url: 'https://a.test/a'}]",
            "more than once: https://a.test/a",
        ),
        ("feeds: [", "cannot read"),
    ],
)
def test_load_feeds_refuses(text: str, message: str, tmp_path: Path) -> None:
    with pytest.raises(NewsError, match=message) as error:
        load_feeds(feeds_file(tmp_path, text))
    assert "\n" not in str(error.value)


def test_load_feeds_without_a_file(tmp_path: Path) -> None:
    with pytest.raises(NewsError, match="cannot read"):
        load_feeds(tmp_path / "missing.yaml")


def test_the_committed_feeds_load() -> None:
    feeds = load_feeds(REAL)

    assert len(feeds) == 18
    assert {feed.source for feed in feeds} == {"vietstock", "cafef", "vnexpress"}


def run_cli(monkeypatch: pytest.MonkeyPatch, folder: Path, answers: httpx.Client) -> None:
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            return NOW.astimezone(tz)

    text = "feeds:\n" + "".join(f"- {{source: {f.source}, url: '{f.url}'}}\n" for f in FEEDS)
    feeds = feeds_file(folder, text)
    monkeypatch.setattr(cli, "datetime", FixedTime)
    monkeypatch.setattr(httpx, "Client", lambda: answers)
    argv = ["prog", "save-news", "--to", str(folder / "out"), "--feeds", str(feeds)]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()


def test_save_news_from_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_cli(monkeypatch, tmp_path, three(rss(item())))

    table = stored(tmp_path / "out")
    assert list(table["url"]) == ["https://alpha.test/one.html", "https://beta.test/own.html"]
    assert set(table["fetched_at"]) == {pd.Timestamp(NOW)}


def test_save_news_exits_naming_the_silent_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, tmp_path, three(404, 404))

    assert exit_info.value.code == 1
    [error] = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert error.getMessage() == "no usable item from any feed of alpha"
    assert len(stored(tmp_path / "out")) == 1
