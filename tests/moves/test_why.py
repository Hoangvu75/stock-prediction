from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from stock_prediction.data import news
from stock_prediction.moves.explain import Answer, Article, Question, Reason
from stock_prediction.moves.questions import QuestionError
from stock_prediction.moves.why import describe, has_evening_news, load_question
from tests.moves import SESSION, article, at, question, write_real, write_table

FRIDAY = date(2027, 3, 5)
MONDAY = date(2027, 3, 8)
LAST = date(2027, 3, 10)


def prices_table() -> pd.DataFrame:
    """Three sessions; Tuesday 9 March is a holiday. DDD left the index on the last one."""
    closes = {
        FRIDAY: {"AAA": 100.0, "BBB": 100.0, "CCC": 100.0, "DDD": 100.0},
        MONDAY: {"AAA": 200.0, "BBB": 200.0, "CCC": 200.0, "DDD": 200.0},
        LAST: {"AAA": 188.4, "BBB": 198.0, "CCC": 200.0, "DDD": 100.0},
    }
    rows = [
        (pd.Timestamp(day), symbol, close)
        for day, of_day in closes.items()
        for symbol, close in of_day.items()
    ]
    return pd.DataFrame(rows, columns=["date", "symbol", "close"])


def store(folder: Path, day: date, *articles: Article) -> None:
    """A file as `save-news` writes it."""
    items = [
        news.Item(a.url, "alpha", a.title, a.summary, a.published_at.astimezone(UTC))
        for a in articles
    ]
    folder.mkdir(parents=True, exist_ok=True)
    table = news._table(items, at(day, 23))
    news.check(table, day).to_parquet(folder / f"{day}.parquet", index=False)


def on(day: date, hour: int, name: str = "") -> Article:
    return article(f"https://alpha.test/{name or day}", f"Title {day}", "Text", at(day, hour))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    write_real(tmp_path)
    write_table(tmp_path / "prices.parquet", prices_table())
    for day in (FRIDAY, MONDAY, LAST, date(2027, 3, 11)):
        store(tmp_path / "news", day, on(day, 16))
    return tmp_path


def load(folder: Path, symbol: str = "AAA", day: date | None = None) -> Question:
    return load_question(
        symbol,
        day,
        str(folder / "news"),
        folder / "prices.parquet",
        folder / "config/companies.yaml",
        folder / "config/universe.yaml",
    )


def message(ask: Callable[[], object]) -> str:
    with pytest.raises(QuestionError) as error:
        ask()
    assert "\n" not in str(error.value)
    return str(error.value)


def test_the_last_session_is_the_default(folder: Path) -> None:
    asked = load(folder)

    # Not the holiday between them
    assert (asked.session, asked.previous_session) == (LAST, MONDAY)
    assert asked.company.name == "Triple A"
    assert (asked.move, asked.median, asked.down, asked.of) == (-5.8, -1.0, 2, 3)


def test_a_day_with_few_prices_is_not_the_last_session(folder: Path) -> None:
    extra = pd.DataFrame({"date": [pd.Timestamp(2027, 3, 11)], "symbol": ["AAA"], "close": [1.0]})
    write_table(folder / "prices.parquet", pd.concat([prices_table(), extra]))

    assert load(folder).session == LAST


def test_another_session_can_be_asked_about(folder: Path) -> None:
    """On that day DDD was a member and CCC was not."""
    asked = load(folder, "DDD", MONDAY)

    assert (asked.session, asked.previous_session) == (MONDAY, FRIDAY)
    assert (asked.move, asked.down, asked.of) == (100.0, 0, 3)


def test_only_the_files_of_these_days_are_read(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: list[str] = []
    original = pd.read_parquet

    def reading(path: str, **options: object) -> pd.DataFrame:
        read.append(Path(path).name)
        return original(path, **options)  # type: ignore[call-overload, no-any-return]

    store(folder / "news", date(2027, 3, 9), on(date(2027, 3, 9), 8))
    monkeypatch.setattr(pd, "read_parquet", reading)

    asked = load(folder)

    assert read[1:] == ["2027-03-08.parquet", "2027-03-09.parquet", "2027-03-10.parquet"]
    assert [a.title for a in asked.articles] == [
        "Title 2027-03-08",
        "Title 2027-03-09",
        "Title 2027-03-10",
    ]


def test_an_article_in_two_files_counts_once(folder: Path) -> None:
    store(folder / "news", LAST, on(LAST, 9), on(LAST, 10, name=str(MONDAY)))

    asked = load(folder)

    assert [a.published_at for a in asked.articles] == [at(MONDAY, 16), at(LAST, 9)]


def test_no_file_of_news_says_how_to_get_it(folder: Path) -> None:
    for path in (folder / "news").iterdir():
        if path.stem in {str(MONDAY), str(LAST)}:
            path.unlink()

    text = message(lambda: load(folder))

    assert "no news from 2027-03-08 to 2027-03-10" in text
    assert f"run `uv run stock-prediction save-news --to {folder / 'news'}`" in text


@pytest.mark.parametrize(
    ("symbol", "day", "expected"),
    [
        ("ZZZ", None, "unknown symbol ZZZ"),
        ("EEE", None, "there is no move of EEE on 2027-03-10"),
        ("AAA", date(2027, 3, 9), "there is no session on 2027-03-09"),
        ("AAA", FRIDAY, "there is no session before 2027-03-05"),
    ],
)
def test_a_question_without_a_move_is_refused(
    symbol: str, day: date | None, expected: str, folder: Path
) -> None:
    assert expected in message(lambda: load(folder, symbol, day))


@pytest.mark.parametrize("close", [None, 0.0])
def test_a_missing_price_before_the_session_gives_no_move(
    close: float | None, folder: Path
) -> None:
    """Not the move since an older price, which would be the move of two sessions."""
    table = prices_table()
    is_before = (table["date"] == pd.Timestamp(MONDAY)) & (table["symbol"] == "AAA")
    table.loc[is_before, "close"] = close
    write_table(folder / "prices.parquet", table)

    assert "there is no move of AAA" in message(lambda: load(folder))
    assert load(folder, "BBB").of == 2


def test_the_same_price_twice_is_refused(folder: Path) -> None:
    write_table(folder / "prices.parquet", pd.concat([prices_table(), prices_table().tail(1)]))

    assert "duplicate" in message(lambda: load(folder))


def test_prices_without_a_row_are_refused(folder: Path) -> None:
    write_table(folder / "prices.parquet", prices_table().head(0))

    assert "there is no session" in message(lambda: load(folder))


def test_missing_prices_say_how_to_get_them(folder: Path) -> None:
    (folder / "prices.parquet").unlink()

    assert "run `uv run dvc pull`" in message(lambda: load(folder))


def test_news_without_a_column_is_refused(folder: Path) -> None:
    write_table(folder / f"news/{LAST}.parquet", pd.DataFrame({"url": ["https://a.test"]}))

    assert "2027-03-10: missing title, summary, published_at" in message(lambda: load(folder))


def test_the_answer_with_reasons() -> None:
    first = article("https://www.alpha.test/one", "Biển Xanh lỗ", "Lỗ 5 tỷ.", at(SESSION, 10, 30))
    second = article("https://beta.test/two", "Giá dầu tăng", "", at(SESSION, 8))
    late = article("https://beta.test/late", "Late", "", at(SESSION, 22))
    answer = Answer((Reason(first.url, "Lỗ 5 tỷ."), Reason(second.url, "Giá dầu tăng")), ())

    text = describe(question(first, second, late, move=-5.8, median=-1.8), answer)

    assert (
        text
        == """\
XFLY giảm 5,8% trong phiên 10/03/2027. VN30: trung vị giảm 1,8%, 18 trên 33 mã giảm.

Tin có thể là lý do:
- "Lỗ 5 tỷ."
  Biển Xanh lỗ (alpha.test, 10/03 10:30)
  https://www.alpha.test/one
- "Giá dầu tăng"
  Giá dầu tăng (beta.test, 10/03 08:00)
  https://beta.test/two

Đây là tin có thể liên quan, không phải lý do được chứng minh.
Đã đọc 2 tin."""
    )


def test_the_answer_without_reasons() -> None:
    text = describe(question(article(), move=3.0, median=0.0), Answer())

    assert (
        text
        == """\
XFLY tăng 3,0% trong phiên 10/03/2027. VN30: trung vị không đổi, 18 trên 33 mã giảm.

Không tìm thấy tin nào giải thích được mức thay đổi này.
Đã đọc 1 tin."""
    )


def test_a_stock_that_did_not_move() -> None:
    assert describe(question(move=0.0), Answer()).startswith("XFLY không đổi trong phiên")


def test_control_characters_are_not_printed() -> None:
    """They could hide or change what a terminal shows; a line break is only a space."""
    source = article("https://alpha.test/a", "\x1b[31mRed\x07 title\u202e", "One\n\x00two")
    answer = Answer((Reason(source.url, "One\n\x00two\x9b"),), ())

    lines = describe(question(source), answer).splitlines()

    assert lines[3] == '- "One two"'
    assert lines[4] == "  [31mRed title (alpha.test, 10/03 09:00)"


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        (at(SESSION, 15), False),
        (at(SESSION, 15, 0, 1), True),
        (at(SESSION, 21), True),
        (at(SESSION, 21, 0, 1), False),
        (at(SESSION - timedelta(days=1), 16), False),
        # 15:30 in Vietnam
        (datetime(2027, 3, 10, 8, 30, tzinfo=UTC), True),
    ],
)
def test_news_of_the_evening_is_from_after_the_close(moment: datetime, expected: bool) -> None:
    articles = [article(published_at=at(SESSION, 9)), article(published_at=moment)]

    assert has_evening_news(articles, SESSION) is expected


def test_the_day_of_the_previous_session_is_read_to_its_end(folder: Path) -> None:
    """News of the evening after the previous session is in its own file."""
    asked = load(folder)

    assert asked.articles[0].published_at == at(asked.previous_session, 16)
    assert asked.articles[-1].published_at.date() - asked.previous_session == timedelta(days=2)
