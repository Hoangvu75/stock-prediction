import unicodedata
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import pytest

from stock_prediction.moves.explain import (
    Answer,
    Article,
    Chooser,
    Company,
    Question,
    Reason,
    explain,
    in_time,
    mentions,
)
from tests.moves import BEFORE, COMPANY, SESSION, article, at, question

A_SECOND = timedelta(seconds=1)


def choosing(*reasons: Reason) -> Chooser:
    return lambda question, articles: reasons


def is_supported(sentence: str, source: Article, asked: Question | None = None) -> bool:
    answer = explain(asked or question(source), choosing(Reason(source.url, sentence)))
    if answer.corrections:
        assert answer == Answer((Reason(source.url, source.title),), ("unsupported number",))
        return False
    assert answer.reasons == (Reason(source.url, sentence),)
    return True


@pytest.mark.parametrize(
    ("published_at", "kept"),
    [
        (at(BEFORE, 15) - A_SECOND, False),
        (at(BEFORE, 15), False),
        (at(BEFORE, 15) + A_SECOND, True),
        (at(SESSION, 21) - A_SECOND, True),
        (at(SESSION, 21), True),
        (at(SESSION, 21) + A_SECOND, False),
        # The same edges in another time zone
        (datetime(2027, 3, 9, 8, 0, tzinfo=UTC), False),
        (datetime(2027, 3, 10, 14, 0, tzinfo=UTC), True),
    ],
)
def test_in_time_from_the_last_close_to_the_evening(published_at: datetime, kept: bool) -> None:
    source = article(published_at=published_at)

    assert in_time(question(source)) == ((source,) if kept else ())


def test_in_time_gives_the_oldest_first_and_then_by_url() -> None:
    late = article("a", published_at=at(SESSION, 12))
    second, first = article("c"), article("b")

    assert in_time(question(late, second, first)) == (first, second, late)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("MB, and others", True),
        ("Shares of MB", True),
        ("MBS rises", False),
        ("SMB rises", False),
        ("MB2 rises", False),
        ("MB_ rises", False),
        ("ĐMB rises", False),
        ("MBở rises", False),
        ("mb rises", False),
        ("The airline (XFLY) falls", True),
        ("Hãng Biển Xanh bay", True),
        ("Biển xanh", False),
        ("Biển Xanhh", False),
        ("Nothing", False),
        # A letter and its accents as separate characters
        (unicodedata.normalize("NFD", "Hãng Biển Xanh bay"), True),
        (unicodedata.normalize("NFD", "MBở rises"), False),
    ],
)
def test_mentions_whole_words_in_the_title_or_the_summary(text: str, found: bool) -> None:
    assert mentions(article(title=text), COMPANY) is found
    assert mentions(article(summary=text), COMPANY) is found


def test_a_name_is_text_and_not_a_pattern() -> None:
    company = Company("XFLY", "A.B", ("A.B",), "airline")

    assert mentions(article(title="A.B rises"), company)
    assert not mentions(article(title="AxB rises"), company)


def test_a_name_does_not_continue_from_the_title_into_the_summary() -> None:
    assert not mentions(article(title="Biển", summary="Xanh"), COMPANY)


def test_the_chooser_never_sees_an_article_out_of_time() -> None:
    old = article("old", published_at=at(BEFORE, 15))
    good = article("good")
    late = article("late", published_at=at(SESSION, 22))
    seen: list[Article] = []

    def choose(question: Question, articles: Sequence[Article]) -> list[Reason]:
        seen.extend(articles)
        return [Reason("late", "It came too late")]

    answer = explain(question(late, good, old), choose)

    assert seen == [good]
    assert answer == Answer((), ("unknown source",))


@pytest.mark.parametrize("articles", [(), (article(published_at=at(SESSION, 22)),)])
def test_the_chooser_is_not_called_without_articles(articles: tuple[Article, ...]) -> None:
    def refuse(question: Question, articles: Sequence[Article]) -> list[Reason]:
        pytest.fail("called without articles")

    assert explain(question(*articles), refuse) == Answer((), ())


def test_a_good_answer_stays_as_it_is() -> None:
    reasons = (Reason("b", "Second"), Reason("a", "First"))

    answer = explain(question(article("a"), article("b")), choosing(*reasons))

    assert answer == Answer(reasons, ())


def test_every_unknown_source_is_a_correction() -> None:
    chosen = choosing(Reason("x", "One"), Reason("a", "Good"), Reason("x", "Two"))

    answer = explain(question(article("a")), chosen)

    assert answer == Answer((Reason("a", "Good"),), ("unknown source", "unknown source"))


def test_the_same_source_twice_keeps_the_first_silently() -> None:
    chosen = choosing(Reason("a", "First"), Reason("b", "Other"), Reason("a", "Again 63"))

    answer = explain(question(article("a"), article("b")), chosen)

    assert answer == Answer((Reason("a", "First"), Reason("b", "Other")), ())


def test_more_than_two_reasons_are_one_correction() -> None:
    urls = ["d", "c", "b", "a"]

    answer = explain(question(*map(article, urls)), choosing(*(Reason(url, "x") for url in urls)))

    assert answer == Answer((Reason("d", "x"), Reason("c", "x")), ("too many reasons",))


def test_the_rules_apply_in_their_order() -> None:
    """An unknown or repeated source takes no place, and a dropped reason has no wrong number."""
    chosen = choosing(
        Reason("x", "Unknown 63"),
        Reason("a", "First 63"),
        Reason("a", "Again"),
        Reason("b", "Second"),
        Reason("c", "Third 63"),
    )

    answer = explain(question(article("a"), article("b"), article("c")), chosen)

    assert answer == Answer(
        (Reason("a", "Made-up title"), Reason("b", "Second")),
        ("unknown source", "too many reasons", "unsupported number"),
    )


@pytest.mark.parametrize("sentence", ["", " \n"])
def test_an_empty_sentence_becomes_the_title_without_a_correction(sentence: str) -> None:
    answer = explain(question(article("a")), choosing(Reason("a", sentence)))

    assert answer == Answer((Reason("a", "Made-up title"),), ())


@pytest.mark.parametrize(
    ("written", "said", "same"),
    [
        ("28,5", "28.5", True),
        ("28.5", "28,50", True),
        ("28.50", "28,5", True),
        ("8.400", "8,400", True),
        ("8.400", "8400", True),
        ("8400", "8,400", True),
        ("28.500", "28500", True),
        ("28.500", "28.5", False),
        ("0.500", "0,5", True),
        ("0.500", "500", False),
        ("1.234.567", "1,234,567", True),
        ("1.234.567", "1234567", True),
        ("1.234,5", "1,234.50", True),
        ("1.234,5", "12345", False),
        ("5.0", "5", True),
        ("05", "5", True),
        ("50", "5", False),
        ("28.5.7", "28,5,7", True),
        ("28.5.7", "28.57", False),
    ],
)
def test_numbers_are_compared_in_one_form(written: str, said: str, same: bool) -> None:
    source = article(title=f"Lãi {written} tỷ")

    assert is_supported(f"Profit of {said}.", source) is same
    assert is_supported(f"Profit of {written}.", article(title=f"Lãi {said} tỷ")) is same


def test_numbers_of_the_title_and_the_summary_are_supported() -> None:
    source = article(title="Lãi 2.100 tỷ", summary="Năm trước 8.400 tỷ")

    assert is_supported("From 8,400 to 2,100", source)


def test_a_computed_number_is_not_supported() -> None:
    source = article(title="Lãi 187 tỷ", summary="Cùng kỳ 512 tỷ")

    assert not is_supported("Profit fell 63%, from 512 to 187", source)


def test_a_number_of_another_article_is_not_supported() -> None:
    source, other = article("a"), article("b", title="Lãi 187 tỷ")

    assert not is_supported("Profit of 187", source, question(source, other))


@pytest.mark.parametrize(
    ("number", "supported"),
    [
        ("6.25", True),
        ("6,3", True),
        ("6", True),
        ("6.2", False),
        ("7", False),
        ("1.46", True),
        ("1.5", True),
        ("1", True),
        ("1.455", False),
        ("2", False),
        ("18", True),
        ("33", True),
        ("15", False),
    ],
)
def test_the_move_and_the_market_are_supported(number: str, supported: bool) -> None:
    """Halves are rounded up, as a reader does it, not to the next even digit."""
    source = article()
    asked = question(source, move=-6.25, median=-1.455)

    assert is_supported(f"The number {number}", source, asked) is supported


def test_a_half_percent_is_rounded_up() -> None:
    source = article()

    assert is_supported("About 7%", source, question(source, move=-6.5))


def test_the_day_of_the_session_and_of_the_article_are_supported() -> None:
    # Still the 9th in UTC
    source = article(published_at=datetime(2027, 3, 9, 17, 30, tzinfo=UTC))
    evening = article(published_at=at(BEFORE, 19))

    assert is_supported("On 10/03/2027", source)
    assert not is_supported("On 9/3/2027", source)
    assert is_supported("On 9/3/2027, before 10/3", evening)


def test_the_year_of_the_article_can_be_the_one_before() -> None:
    source = article(published_at=at(date(2026, 12, 31), 16))
    asked = Question(
        "made-up", COMPANY, date(2027, 1, 4), date(2026, 12, 31), 5.0, 0.5, 9, 33, (source,)
    )

    assert is_supported("From 31/12/2026 to 4/1/2027", source, asked)
    assert not is_supported("In 2025", source, asked)
