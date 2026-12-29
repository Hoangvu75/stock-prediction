"""Compare answers with the expected ones."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from stock_prediction.moves.explain import (
    Answer,
    Article,
    Chooser,
    Question,
    Reason,
    explain,
    mentions,
)
from stock_prediction.moves.questions import KINDS, Case


@dataclass(frozen=True)
class Grade:
    case: Case
    answer: Answer

    @property
    def wrong(self) -> tuple[str, ...]:
        """The cited articles that are no reason for the move."""
        key = self.case.key
        cited = (reason.url for reason in self.answer.reasons)
        return tuple(url for url in cited if url not in key.right | key.allowed)

    @property
    def found(self) -> bool:
        right = self.case.key.right
        return not right or any(reason.url in right for reason in self.answer.reasons)

    @property
    def clean(self) -> bool:
        return not self.wrong

    @property
    def passed(self) -> bool:
        return self.found and self.clean


def grade(cases: Sequence[Case], choose: Chooser) -> list[Grade]:
    return [Grade(case, explain(case.question, choose)) for case in cases]


def _count(grades: Sequence[Grade]) -> dict[str, int]:
    return {"questions": len(grades), "passed": sum(grade.passed for grade in grades)}


def summary(name: str, grades: Sequence[Grade], model: str | None = None) -> dict[str, Any]:
    """The result in numbers and ids only, so that it can be public.

    `model` is the name of the language model, if one chose the articles.

    Most questions have no reason to find, so whoever always says nothing passes most of them. The
    total hides that; the two groups show it.
    """
    kinds = {
        kind: _count(of_kind)
        for kind in KINDS
        if (of_kind := [grade for grade in grades if grade.case.key.kind == kind])
    }
    return {
        "chooser": name,
        **({} if model is None else {"model": model}),
        **_count(grades),
        "with_reason": _count([grade for grade in grades if grade.case.key.right]),
        "without_reason": _count([grade for grade in grades if not grade.case.key.right]),
        "corrections": sum(len(grade.answer.corrections) for grade in grades),
        "kinds": kinds,
        "failed": sorted(grade.case.question.id for grade in grades if not grade.passed),
    }


def say_nothing(question: Question, articles: Sequence[Article]) -> list[Reason]:
    """Right whenever there is no reason to find, which a model has to beat."""
    return []


def newest_mention(question: Question, articles: Sequence[Article]) -> list[Reason]:
    """What a search for the company would find first."""
    found = [article for article in articles if mentions(article, question.company)]
    if not found:
        return []
    newest = max(found, key=lambda article: (article.published_at, article.url))
    return [Reason(newest.url, newest.title)]
