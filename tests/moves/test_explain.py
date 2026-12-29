import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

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
    reasons = (Reason("b", "Made-up title"), Reason("a", "MADE-UP"))

    answer = explain(question(article("a"), article("b")), choosing(*reasons))

    assert answer == Answer(reasons, ())


def test_every_unknown_source_is_a_correction() -> None:
    chosen = choosing(Reason("x", "One"), Reason("a", "title"), Reason("x", "Two"))

    answer = explain(question(article("a")), chosen)

    assert answer == Answer((Reason("a", "title"),), ("unknown source", "unknown source"))


def test_the_same_source_twice_keeps_the_first_silently() -> None:
    chosen = choosing(Reason("a", "title"), Reason("b", "Made-up"), Reason("a", "Changed"))

    answer = explain(question(article("a"), article("b")), chosen)

    assert answer == Answer((Reason("a", "title"), Reason("b", "Made-up")), ())


def test_more_than_two_reasons_are_one_correction() -> None:
    urls = ["d", "c", "b", "a"]
    chosen = choosing(*(Reason(url, "title") for url in urls))

    answer = explain(question(*map(article, urls)), chosen)

    assert answer == Answer((Reason("d", "title"), Reason("c", "title")), ("too many reasons",))


def test_the_rules_apply_in_their_order() -> None:
    """An unknown or repeated source takes no place, and a dropped reason has no changed words."""
    chosen = choosing(
        Reason("x", "Unknown and changed"),
        Reason("a", "Changed"),
        Reason("a", "title"),
        Reason("b", "title"),
        Reason("c", "Changed too"),
    )

    answer = explain(question(article("a"), article("b"), article("c")), chosen)

    assert answer == Answer(
        (Reason("a", "Made-up title"), Reason("b", "title")),
        ("unknown source", "too many reasons", "changed the words"),
    )


@pytest.mark.parametrize("quote", ["", " \n", "...", "“”", " … "])
def test_an_empty_quote_becomes_the_title_without_a_correction(quote: str) -> None:
    answer = explain(question(article("a")), choosing(Reason("a", quote)))

    assert answer == Answer((Reason("a", "Made-up title"),), ())


@pytest.mark.parametrize(
    ("quote", "good"),
    [
        ("Biển Xanh lãi 2.100 tỷ đồng", True),
        ("lãi 2.100 tỷ", True),
        ("giảm 5,8% so với “năm trước”", True),
        ("BIỂN XANH LÃI", True),
        ("biển xanh lãi", True),
        ("Biển  Xanh\n lãi\u00a02.100", True),
        # Around the quote, but not in it
        ("“Biển Xanh lãi”", True),
        ('"Biển Xanh lãi"', True),
        ("'Biển Xanh lãi'", True),
        ("\u2018Biển Xanh lãi\u2019", True),
        ("…Biển Xanh lãi...", True),
        ("Biển Xanh lãi.", True),
        (" “Biển Xanh lãi.” ", True),
        ("Biển. Xanh lãi", False),
        ('so với "năm trước"', False),
        ("Biển Xanh lãi!", False),
        # From the title into the summary, with and without a point
        ("tỷ đồng. Lợi nhuận", True),
        ("tỷ đồng Lợi nhuận", True),
        ("tỷ đồng, Lợi nhuận", False),
        ("năm trước”. Biển Xanh", False),
        # Two places of the article with a gap
        ("Biển Xanh 2.100 tỷ", False),
        # Inside a word
        ("iển Xanh", False),
        ("Biển Xan", False),
        ("ợi nhuận", False),
        # A number is one word, with its separators
        ("lãi 2", False),
        ("lãi 2.", False),
        ("100 tỷ đồng", False),
        ("8% so với", False),
        ("% so với", True),
        ("giảm 5,8", True),
        # One word changed, left out or added
        ("Biển Xanh lỗ 2.100 tỷ", False),
        ("Biển Xanh lãi 2.200 tỷ", False),
        ("Lợi nhuận 5,8%", False),
        ("Biển Xanh đã lãi", False),
        ("Bien Xanh lai", False),
        # A letter and its accents as separate characters
        (unicodedata.normalize("NFD", "Biển Xanh lãi"), True),
        (unicodedata.normalize("NFD", "Biển Xanh lỗ"), False),
    ],
)
def test_the_words_of_a_quote_stand_in_the_article(quote: str, good: bool) -> None:
    title, summary = "Biển Xanh lãi 2.100 tỷ đồng", "Lợi nhuận giảm 5,8% so với “năm trước”."
    kept = Answer((Reason("a", quote),), ())
    corrected = Answer((Reason("a", title),), ("changed the words",))

    answer = explain(question(article("a", title, summary)), choosing(Reason("a", quote)))

    assert answer == (kept if good else corrected)


def test_the_article_can_have_its_accents_as_separate_characters() -> None:
    source = article("a", unicodedata.normalize("NFD", "Biển Xanh lãi"))

    assert not explain(question(source), choosing(Reason("a", "biển xanh"))).corrections
    assert explain(question(source), choosing(Reason("a", "biể"))).corrections


def test_a_quote_is_text_and_not_a_pattern() -> None:
    source = article("a", "Lãi (trước thuế) + thưởng")

    assert not explain(question(source), choosing(Reason("a", "(trước thuế) +"))).corrections
    assert explain(question(source), choosing(Reason("a", "Lãi .trước thuế. +"))).corrections


def test_the_words_of_another_article_are_not_a_quote() -> None:
    source, other = article("a"), article("b", title="Lãi 187 tỷ")

    answer = explain(question(source, other), choosing(Reason("a", "Lãi 187 tỷ")))

    assert answer == Answer((Reason("a", "Made-up title"),), ("changed the words",))


def test_a_later_place_counts_when_the_first_is_inside_a_word() -> None:
    source = article("a", "Bank và ngân hàng của Ban")

    assert not explain(question(source), choosing(Reason("a", "ban"))).corrections
