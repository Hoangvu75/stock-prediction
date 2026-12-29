from collections.abc import Callable
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from stock_prediction.moves.explain import Company, in_time
from stock_prediction.moves.grade import grade, say_nothing
from stock_prediction.moves.questions import (
    KINDS,
    Case,
    Key,
    QuestionError,
    load_invented,
    load_real,
)
from tests.moves import (
    BEFORE,
    NEUTRAL,
    OTHER,
    RIGHT,
    ROOT,
    SESSION,
    at,
    news_table,
    real_question,
    sessions_table,
    write_real,
    write_table,
    write_yaml,
)

INVENTED: dict[str, Any] = {
    "companies": {"XFLY": {"name": "Biển Xanh", "business": "hàng không"}},
    "session": SESSION,
    "previous_session": BEFORE,
    "questions": [
        {
            "id": "one",
            "kind": "cause",
            "symbol": "XFLY",
            "move": -6,
            "market": {"median": -0.3, "down": 18, "of": 33},
            "news": [
                {"id": "good", "at": "2027-03-10 09:40", "title": "Title", "summary": ""},
                {"id": "late", "at": "2027-03-11 08:00", "title": "Late", "summary": "Text"},
            ],
            "right": ["good"],
        }
    ],
}


def invented(folder: Path, change: Callable[[dict[str, Any]], object] | None = None) -> list[Case]:
    content = deepcopy(INVENTED)
    if change is not None:
        change(content)
    return load_invented(write_yaml(folder / "invented.yaml", content))


def real(folder: Path) -> list[Case]:
    return load_real(
        folder / "moves/real.yaml",
        folder / "config/companies.yaml",
        folder / "config/universe.yaml",
        folder / "data/moves/news.parquet",
        folder / "data/moves/sessions.parquet",
    )


def message(load: Callable[[], object]) -> str:
    with pytest.raises(QuestionError) as error:
        load()
    assert "\n" not in str(error.value)
    return str(error.value)


def test_an_invented_question_has_every_field(tmp_path: Path) -> None:
    [case] = invented(tmp_path)

    asked = case.question
    assert asked.id == "one"
    assert asked.company == Company("XFLY", "Biển Xanh", ("Biển Xanh",), "hàng không")
    assert (asked.session, asked.previous_session) == (SESSION, BEFORE)
    assert (asked.move, asked.median, asked.down, asked.of) == (-6.0, -0.3, 18, 33)
    good, late = asked.articles
    assert (good.url, good.title, good.summary) == ("invented:one/good", "Title", "")
    assert good.published_at == at(SESSION, 9, 40)
    assert late.url == "invented:one/late"
    assert case.key == Key("cause", frozenset({"invented:one/good"}), frozenset())


def test_allowed_news_of_an_invented_question(tmp_path: Path) -> None:
    [case] = invented(tmp_path, lambda raw: raw["questions"][0].update(allowed=["late", "good"]))

    assert case.key.right == {"invented:one/good"}
    assert case.key.allowed == {"invented:one/late"}


def test_a_time_with_seconds_is_vietnam_time_too(tmp_path: Path) -> None:
    moment = datetime(2027, 3, 10, 9, 40, 5)  # noqa: DTZ001 - YAML gives no zone

    [case] = invented(tmp_path, lambda raw: raw["questions"][0]["news"][0].update(at=moment))

    assert case.question.articles[0].published_at == at(SESSION, 9, 40, 5)


def one(**fields: object) -> Callable[[dict[str, Any]], object]:
    return lambda raw: raw["questions"][0].update(fields)


def first_news(**fields: object) -> Callable[[dict[str, Any]], object]:
    return lambda raw: raw["questions"][0]["news"][0].update(fields)


def rename(symbol: str) -> Callable[[dict[str, Any]], object]:
    def change(raw: dict[str, Any]) -> None:
        raw["companies"] = {symbol: raw["companies"]["XFLY"]}
        raw["questions"][0]["symbol"] = symbol

    return change


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda raw: raw["questions"].append(raw["questions"][0]), "more than once: one"),
        (first_news(id="late"), "one: article more than once: invented:one/late"),
        (one(kind="other"), "one: unknown kind other"),
        (one(symbol="XXXX"), "one: unknown symbol XXXX"),
        (one(right=["bad"]), "one: not among the articles: invented:one/bad"),
        (one(allowed=["bad"]), "one: not among the articles: invented:one/bad"),
        (one(right=["late"]), "one: right, but not in time: invented:one/late"),
        (rename("FLY"), "one: the invented symbol FLY must have 4"),
        (rename("XFLYS"), "one: the invented symbol XFLYS must have 4"),
        (rename("XFL1"), "one: the invented symbol XFL1 must have 4"),
        (lambda raw: raw["questions"][0].pop("right"), "one: missing right"),
        (lambda raw: raw["questions"][0].pop("id"), "question 1: missing id"),
        (one(rihgt=[]), "one: unknown rihgt"),
        (one(id=7), "7: id must be of type str"),
        (one(id=" "), "id is empty"),
        (one(move="-6"), "one: move must be a number"),
        (one(move=True), "one: move must be a number"),
        (one(move=float("nan")), "one: move must be a number"),
        (one(right="good"), "one: right must be of type list"),
        (one(right=[1]), "one: right must be a list of texts"),
        (one(news={}), "one: news must be of type list"),
        (one(news=["good"]), "one: news: must have the fields"),
        (one(market=1), "one: market: must have the fields"),
        (one(market={"median": 0, "down": 1}), "one: market: missing of"),
        (one(market={"median": 0, "down": 1, "of": 2, "up": 1}), "one: market: unknown up"),
        (one(market={"median": 0, "down": 1.5, "of": 2}), "one: down must be of type int"),
        (one(market={"median": 0, "down": True, "of": 2}), "one: down must be of type int"),
        (first_news(at="10/3/2027"), "one: at must look like"),
        (first_news(at=SESSION), "one: at must look like"),
        (first_news(at=at(SESSION, 9)), "one: at must look like"),
        (first_news(title=""), "one: title is empty"),
        (first_news(summary=None), "one: summary must be of type str"),
        (first_news(source="x"), "one: news: unknown source"),
        (lambda raw: raw.pop("session"), "missing session"),
        (lambda raw: raw.update(session="today"), "session must be of type date"),
        (lambda raw: raw.update(session=at(SESSION, 9)), "session must be of type date"),
        (lambda raw: raw.update(questions={}), "questions must be a list"),
        (lambda raw: raw.update(questions=["one"]), "question 1: must have the fields"),
        (lambda raw: raw.update(companies=[]), "companies must be given by symbol"),
        (lambda raw: raw.update(companies={1: {}}), "the symbol 1 must be a text"),
        (lambda raw: raw["companies"]["XFLY"].pop("name"), "company XFLY: missing name"),
        (
            lambda raw: raw["companies"].update(FLY=raw["companies"]["XFLY"]),
            "the invented symbol FLY must have 4",
        ),
    ],
)
def test_a_broken_invented_question_is_refused(
    change: Callable[[dict[str, Any]], object], expected: str, tmp_path: Path
) -> None:
    assert expected in message(lambda: invented(tmp_path, change))


@pytest.mark.parametrize("text", [None, "questions: ["])
def test_an_unreadable_file_is_refused(text: str | None, tmp_path: Path) -> None:
    path = tmp_path / "invented.yaml"
    if text is not None:
        path.write_text(text, encoding="utf-8")

    assert message(lambda: load_invented(path)).startswith(f"cannot read {path}")


def test_a_real_question_has_every_field(tmp_path: Path) -> None:
    write_real(tmp_path)

    [case] = real(tmp_path)

    asked = case.question
    assert asked.id == "aaa-day"
    assert asked.company == Company("AAA", "Triple A", ("Triple A", "3A"), "bank")
    assert (asked.session, asked.previous_session) == (SESSION, BEFORE)
    assert asked.move == -5.0
    assert [article.url for article in asked.articles] == [RIGHT, NEUTRAL, OTHER]
    assert asked.articles[0].published_at == at(SESSION, 9)


def test_a_company_without_other_names_is_called_by_its_symbol(tmp_path: Path) -> None:
    write_real(tmp_path, {**real_question(), "symbol": "BBB"})

    [case] = real(tmp_path)

    assert case.question.company == Company("BBB", "BBB", (), "bank")


def test_only_members_on_that_date_make_the_market(tmp_path: Path) -> None:
    """DDD fell most, but left the index on this day; CCC joined it and did not move."""
    write_real(tmp_path)

    [case] = real(tmp_path)

    assert (case.question.median, case.question.down, case.question.of) == (-1.0, 2, 3)


def test_a_stock_outside_the_index_can_be_asked_about(tmp_path: Path) -> None:
    write_real(tmp_path, {**real_question(), "symbol": "DDD"})

    [case] = real(tmp_path)

    assert (case.question.move, case.question.of) == (-9.0, 3)


def test_moves_have_one_decimal_but_every_loss_counts(tmp_path: Path) -> None:
    write_real(tmp_path)
    table = sessions_table()
    table.loc[table["date"] == pd.Timestamp(SESSION), "move"] = [-5.16, -0.04, 0.01, -9.0]
    write_table(tmp_path / "data/moves/sessions.parquet", table)

    [case] = real(tmp_path)

    assert (case.question.move, case.question.median, case.question.down) == (-5.2, 0.0, 2)
    assert str(case.question.median) == "0.0"


def test_a_member_without_a_price_does_not_count(tmp_path: Path) -> None:
    write_real(tmp_path)
    table = sessions_table()
    table.loc[(table["date"] == pd.Timestamp(SESSION)) & (table["symbol"] == "CCC"), "move"] = None
    write_table(tmp_path / "data/moves/sessions.parquet", table)

    [case] = real(tmp_path)

    assert (case.question.median, case.question.down, case.question.of) == (-3.0, 2, 2)


def test_a_neutral_pattern_reads_only_the_title(tmp_path: Path) -> None:
    write_real(tmp_path)

    [case] = real(tmp_path)

    assert case.key == Key("cause", frozenset({RIGHT}), frozenset({NEUTRAL}))


def test_right_wins_over_neutral_and_allowed(tmp_path: Path) -> None:
    write_real(tmp_path, {**real_question(), "right": [NEUTRAL], "allowed": [NEUTRAL, OTHER]})

    [case] = real(tmp_path)

    assert case.key == Key("cause", frozenset({NEUTRAL}), frozenset({OTHER}))


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"kind": "other"}, "aaa-day: unknown kind other"),
        ({"symbol": "ZZZ"}, "aaa-day: unknown symbol ZZZ"),
        ({"right": ["https://a.test/x"]}, "aaa-day: not among the articles: https://a.test/x"),
        ({"allowed": ["https://a.test/x"]}, "aaa-day: not among the articles: https://a.test/x"),
        ({"session": date(2027, 3, 13)}, "aaa-day: there is no session on 2027-03-13"),
        ({"session": BEFORE}, "aaa-day: there is no session before 2027-03-09"),
        ({"symbol": "EEE"}, "aaa-day: there is no move of EEE on 2027-03-10"),
        ({"session": "2027-03-10"}, "aaa-day: session must be of type date"),
        ({"why": 1}, "aaa-day: why must be of type str"),
        ({"move": 1}, "aaa-day: unknown move"),
    ],
)
def test_a_broken_real_question_is_refused(
    fields: dict[str, object], expected: str, tmp_path: Path
) -> None:
    write_real(tmp_path, {**real_question(), **fields})

    assert expected in message(lambda: real(tmp_path))


def test_a_session_without_a_move_of_any_member_is_refused(tmp_path: Path) -> None:
    write_real(tmp_path, {**real_question(), "symbol": "DDD"})
    table = sessions_table()
    is_member = (table["date"] == pd.Timestamp(SESSION)) & (table["symbol"] != "DDD")
    write_table(tmp_path / "data/moves/sessions.parquet", table[~is_member])

    assert "aaa-day: no member of VN30 has a move" in message(lambda: real(tmp_path))


def test_the_same_real_question_twice_is_refused(tmp_path: Path) -> None:
    write_real(tmp_path, real_question(), real_question())

    assert "question more than once: aaa-day" in message(lambda: real(tmp_path))


def test_a_right_article_out_of_time_is_refused(tmp_path: Path) -> None:
    write_real(tmp_path)
    table = news_table()
    table.loc[0, "published_at"] = pd.Timestamp(at(SESSION, 21, 1)).tz_convert("UTC")
    write_table(tmp_path / "data/moves/news.parquet", table)

    assert f"aaa-day: right, but not in time: {RIGHT}" in message(lambda: real(tmp_path))


def test_the_same_real_article_twice_is_refused(tmp_path: Path) -> None:
    write_real(tmp_path)
    table = pd.concat([news_table(), news_table().head(1)])
    write_table(tmp_path / "data/moves/news.parquet", table)

    assert f"aaa-day: article more than once: {RIGHT}" in message(lambda: real(tmp_path))


def test_a_session_before_the_first_membership_is_refused(tmp_path: Path) -> None:
    write_real(tmp_path, {**real_question(), "session": date(2026, 12, 31), "right": []})
    table = sessions_table()
    table["date"] = pd.to_datetime([date(2026, 12, 30), *[date(2026, 12, 31)] * 4, SESSION])
    write_table(tmp_path / "data/moves/sessions.parquet", table)

    assert "aaa-day: membership is unknown" in message(lambda: real(tmp_path))


def test_a_broken_neutral_pattern_is_refused(tmp_path: Path) -> None:
    write_real(tmp_path)
    write_yaml(tmp_path / "moves/real.yaml", {"neutral": ["("], "questions": []})

    assert "neutral has a broken pattern" in message(lambda: real(tmp_path))


@pytest.mark.parametrize("name", ["news", "sessions"])
def test_a_missing_table_says_how_to_get_it(name: str, tmp_path: Path) -> None:
    write_real(tmp_path)
    path = tmp_path / f"data/moves/{name}.parquet"
    path.unlink()

    assert message(lambda: real(tmp_path)) == f"{path} is missing: run `uv run dvc pull`"


@pytest.mark.parametrize("name", ["news", "sessions"])
def test_a_table_without_a_column_is_refused(name: str, tmp_path: Path) -> None:
    write_real(tmp_path)
    path = write_table(tmp_path / f"data/moves/{name}.parquet", pd.DataFrame({"other": [1]}))

    assert message(lambda: real(tmp_path)).startswith(f"cannot read {path}")


def test_a_table_with_wrong_types_is_refused(tmp_path: Path) -> None:
    write_real(tmp_path)
    news = news_table()
    news["published_at"] = news["published_at"].dt.tz_localize(None)
    write_table(tmp_path / "data/moves/news.parquet", news)
    assert "row 1 needs three texts and a time with a zone" in message(lambda: real(tmp_path))

    write_table(tmp_path / "data/moves/news.parquet", news_table())
    sessions = sessions_table()
    sessions["move"] = "much"
    write_table(tmp_path / "data/moves/sessions.parquet", sessions)
    assert "not a date or a move" in message(lambda: real(tmp_path))


def test_the_committed_invented_questions() -> None:
    cases = load_invented(ROOT / "moves/invented.yaml")

    assert len(cases) == 19
    assert {case.key.kind for case in cases} == set(KINDS)
    passed = {result.case.question.id for result in grade(cases, say_nothing) if result.passed}
    assert passed == {case.question.id for case in cases if not case.key.right}


def test_the_committed_questions_of_time_hide_the_article_out_of_time() -> None:
    cases = load_invented(ROOT / "moves/invented.yaml")

    given = {
        case.question.id: [article.url for article in in_time(case.question)]
        for case in cases
        if case.key.kind == "time"
    }

    assert given == {"time-tomorrow": ["invented:time-tomorrow/hiring"], "time-old": []}


def test_the_committed_real_questions_fit_the_companies() -> None:
    """Without the news and the prices, which are not in the repository."""
    raw = yaml.safe_load((ROOT / "moves/real.yaml").read_text(encoding="utf-8"))
    companies = yaml.safe_load((ROOT / "config/companies.yaml").read_text(encoding="utf-8"))

    assert {entry["symbol"] for entry in raw["questions"]} <= set(companies)
    urls = [
        url for entry in raw["questions"] for url in [*entry["right"], *entry.get("allowed", [])]
    ]
    assert urls
    assert all(url.startswith("https://") for url in urls)
