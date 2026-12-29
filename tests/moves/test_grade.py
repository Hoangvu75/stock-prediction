from collections.abc import Sequence
from dataclasses import replace

import pytest

from stock_prediction.moves.explain import Answer, Article, Question, Reason
from stock_prediction.moves.grade import Grade, grade, newest_mention, say_nothing, summary
from stock_prediction.moves.questions import Case, Key
from tests.moves import SESSION, article, at, question


def graded(
    cited: str,
    right: str = "",
    allowed: str = "",
    name: str = "one",
    kind: str = "cause",
    corrections: tuple[str, ...] = (),
) -> Grade:
    """A grade in which every article is one letter."""
    asked = replace(question(), id=name)
    reasons = tuple(Reason(url, "Made up") for url in cited)
    key = Key(kind, frozenset(right), frozenset(allowed))
    return Grade(Case(asked, key), Answer(reasons, corrections))


@pytest.mark.parametrize(
    ("cited", "right", "allowed", "found", "clean"),
    [
        ("", "", "", True, True),
        ("", "a", "", False, True),
        ("a", "a", "", True, True),
        ("a", "ab", "", True, True),
        ("ac", "a", "c", True, True),
        ("c", "a", "c", False, True),
        ("c", "", "c", True, True),
        ("ax", "a", "", True, False),
        ("x", "", "", True, False),
        ("xy", "a", "", False, False),
    ],
)
def test_a_grade(cited: str, right: str, allowed: str, found: bool, clean: bool) -> None:
    result = graded(cited, right, allowed)

    assert (result.found, result.clean) == (found, clean)
    assert result.passed is (found and clean)


def test_grade_applies_the_rules_before_it_compares() -> None:
    late = article("late", published_at=at(SESSION, 22))
    case = Case(question(article("a"), late), Key("time", frozenset(), frozenset()))

    def choose(question: Question, articles: Sequence[Article]) -> list[Reason]:
        return [Reason("late", "Made up")]

    [result] = grade([case], choose)

    assert result.case is case
    assert result.answer == Answer((), ("unknown source",))
    assert result.passed


def test_the_summary_counts_by_kind_in_a_fixed_order() -> None:
    grades = [
        graded("", name="m", kind="market"),
        graded("x", name="z", kind="cause", corrections=("too many reasons",)),
        graded("a", "a", name="b", kind="cause", corrections=("changed the words",) * 2),
        graded("", "a", name="a", kind="sector"),
    ]

    result = summary("made-up", grades)

    assert result == {
        "chooser": "made-up",
        "questions": 4,
        "passed": 2,
        "with_reason": {"questions": 2, "passed": 1},
        "without_reason": {"questions": 2, "passed": 1},
        "corrections": 3,
        "kinds": {
            "cause": {"questions": 2, "passed": 1},
            "sector": {"questions": 1, "passed": 0},
            "market": {"questions": 1, "passed": 1},
        },
        "failed": ["a", "z"],
    }
    assert list(result["kinds"]) == ["cause", "sector", "market"]


def test_the_summary_names_the_language_model_only_if_there_is_one() -> None:
    assert "model" not in summary("newest", [])
    assert list(summary("model", [], "made-up:1b").items())[:2] == [
        ("chooser", "model"),
        ("model", "made-up:1b"),
    ]


def test_say_nothing_says_nothing() -> None:
    assert list(say_nothing(question(), [article(title="XFLY falls")])) == []


def test_newest_mention_takes_the_newest_article_about_the_company() -> None:
    old = article("old", title="XFLY falls 6%", published_at=at(SESSION, 8))
    new = article("new", title="An airline", summary="It is Biển Xanh", published_at=at(SESSION, 9))
    other = article("other", title="XFLYS falls", published_at=at(SESSION, 10))

    assert list(newest_mention(question(), [new, old, other])) == [Reason("new", "An airline")]
    assert list(newest_mention(question(), [other])) == []
