"""Command line entry point of `explain-moves`, run in the root of the repository.

The logs of CI are public and the news belongs to the newspapers, so `grade`, `check` and `nightly`
print no title or summary. `why` is for a person at a terminal and quotes them.
"""

import argparse
import json
import logging
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from stock_prediction.moves.explain import Answer, Chooser, Question, explain
from stock_prediction.moves.gate import REPORT, GateError, compare, outdated
from stock_prediction.moves.gate import describe as describe_comparison
from stock_prediction.moves.grade import Grade, grade, newest_mention, say_nothing, summary
from stock_prediction.moves.model import (
    LanguageModel,
    ModelError,
    Observer,
    Ollama,
    Prompt,
    Settings,
)
from stock_prediction.moves.questions import Case, QuestionError, load_invented, load_real
from stock_prediction.moves.why import (
    NO_EVENING_NEWS,
    describe,
    has_evening_news,
    load_question,
)
from stock_prediction.online import MaterializeError

INVENTED = Path("moves/invented.yaml")
REAL = Path("moves/real.yaml")
COMPANIES = Path("config/companies.yaml")
UNIVERSE = Path("config/universe.yaml")
NEWS = Path("data/moves/news.parquet")
SESSIONS = Path("data/moves/sessions.parquet")
SETTINGS = Path("moves/settings.yaml")
PROMPT = Path("moves/prompt.txt")
OLLAMA_URL = "http://localhost:11434"


@contextmanager
def _language_model(watch: Observer = nullcontext) -> Iterator[LanguageModel]:
    """The model of the settings, after a check that the server has exactly this one."""
    settings, prompt = Settings.load(SETTINGS), Prompt.load(PROMPT)
    url = os.environ.get("OLLAMA_URL") or OLLAMA_URL
    if not url.startswith(("http://", "https://")):
        raise ModelError("OLLAMA_URL must start with http:// or https://")
    try:
        client = httpx.Client(base_url=url)
    except httpx.InvalidURL as error:
        raise ModelError(f"OLLAMA_URL is not an address: {error}") from error
    with client:
        ollama = Ollama(client)
        ollama.check(settings)
        yield LanguageModel(settings, prompt, ollama, watch)


# Built only when chosen, because the model needs a server
CHOOSERS: dict[str, Callable[[], AbstractContextManager[Chooser]]] = {
    "nothing": lambda: nullcontext(say_nothing),
    "newest": lambda: nullcontext(newest_mention),
    "model": _language_model,
}


def _cases(only: str | None) -> list[Case]:
    cases: list[Case] = []
    if only != "real":
        cases += load_invented(INVENTED)
    if only != "invented":
        cases += load_real(REAL, COMPANIES, UNIVERSE, NEWS, SESSIONS)
    return cases


def _line(result: Grade) -> str:
    problems: list[str] = []
    if not result.found:
        problems.append("missed the reason")
    if not result.clean:
        problems.append(f"cited {len(result.wrong)} wrong article(s)")
    verdict = "ok" if result.passed else "WRONG"
    line = f"{verdict:<5}  {result.case.question.id}  {result.case.key.kind}"
    return f"{line}  {', '.join(problems)}" if problems else line


def _table(totals: dict[str, Any]) -> str:
    rows = {
        **totals["kinds"],
        "a reason to find": totals["with_reason"],
        "nothing to find": totals["without_reason"],
        "total": totals,
    }
    return "\n".join(
        f"{name:<16}  {row['passed']:>3} / {row['questions']}" for name, row in rows.items()
    )


def run_grade(args: argparse.Namespace) -> None:
    cases = _cases(args.only)
    with CHOOSERS[args.by]() as choose:
        grades = grade(cases, choose)
        model = choose.name if isinstance(choose, LanguageModel) else None
    for result in grades:
        print(_line(result))
    totals = summary(args.by, grades, model)
    print(f"\n{_table(totals)}")
    if args.report is not None:
        text = json.dumps(totals, indent=2, ensure_ascii=False)
        args.report.write_text(text + "\n", encoding="utf-8")


def _answer(question: Question, trace: bool) -> Answer:
    if not trace:
        with _language_model() as choose:
            return explain(question, choose)
    # MLflow takes seconds to import, which an answer without a trace should not pay for
    from stock_prediction.moves.trace import Tracer

    tracer = Tracer(PROMPT)
    with _language_model(tracer) as choose:
        try:
            answer, _ = tracer.explain(question, choose)
        finally:
            tracer.finish()
    return answer


def run_why(args: argparse.Namespace) -> None:
    question = load_question(args.symbol, args.session, args.news, args.prices, COMPANIES, UNIVERSE)
    print(describe(question, _answer(question, args.trace)))
    if not has_evening_news(question.articles, question.session):
        print(NO_EVENING_NEWS)


def run_nightly(args: argparse.Namespace) -> None:
    import psycopg

    from stock_prediction.moves import nightly
    from stock_prediction.moves.trace import Tracer

    news = args.news or f"{args.source.rstrip('/')}/news"
    questions = nightly.load_questions(args.session, args.source, news, COMPANIES, UNIVERSE)
    try:
        # Before the questions, which take minutes and would be lost without a database
        with psycopg.connect(autocommit=True) as connection:
            explanations: list[nightly.Explanation] = []
            if questions:
                tracer = Tracer(PROMPT)
                with _language_model(tracer) as choose:
                    explanations = nightly.ask(questions, choose, tracer)
            nightly.store(connection, args.session, explanations)
    except psycopg.Error as error:
        # The other lines can repeat a row, and so the text of an article
        raise MaterializeError(f"PostgreSQL: {str(error).partition('\n')[0]}") from error


def run_check(args: argparse.Namespace) -> None:
    root = Path()
    if changed := outdated(root):
        raise GateError(
            f"The score in {REPORT} is not of this version. Changed since: {', '.join(changed)}. "
            "Run on a machine with a graphics card: uv run dvc repro moves/dvc.yaml"
        )
    # A wrong path must not look like a main without a score
    if not args.main.is_dir():
        raise GateError(f"{args.main} is not a folder")
    if not (args.main / REPORT).exists():
        print(f"There is nothing to compare with: main has no {REPORT}")
        return
    result = compare(args.main, root)
    text = describe_comparison(result)
    print(text)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as file:
            file.write(text + "\n")
    if result.is_worse:
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="explain-moves")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("grade", help="grade explanations of price moves")
    command.add_argument("--by", choices=CHOOSERS, required=True, help="who chooses the articles")
    command.add_argument("--only", choices=("invented", "real"), help="default: both files")
    command.add_argument("--report", type=Path, metavar="FILE", help="write the result as JSON")
    command.set_defaults(run=run_grade)

    command = commands.add_parser("why", help="look for news that explains a move of a stock")
    command.add_argument("symbol", type=str.upper, metavar="SYMBOL")
    command.add_argument(
        "--session",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="default: the last one in the prices",
    )
    command.add_argument("--news", default="data/news", help="s3:// or a folder of save-news")
    command.add_argument("--prices", type=Path, default=Path("data/raw/prices_dnse.parquet"))
    command.add_argument(
        "--trace", action="store_true", help="keep a trace of the answer in MLflow"
    )
    command.set_defaults(run=run_why)

    command = commands.add_parser(
        "nightly", help="explain the large moves of a session and store the answers in PostgreSQL"
    )
    command.add_argument("--session", type=date.fromisoformat, required=True, metavar="YYYY-MM-DD")
    command.add_argument("--source", required=True, help="s3:// or a folder of sessions")
    command.add_argument(
        "--news", help="s3:// or a folder of save-news; default: the folder news in the source"
    )
    command.set_defaults(run=run_nightly)

    command = commands.add_parser("check", help="refuse a score that is outdated or below main")
    command.add_argument(
        "--main", type=Path, required=True, metavar="DIR", help="a checkout of main"
    )
    command.add_argument(
        "--summary", type=Path, metavar="FILE", help="append the comparison to this file"
    )
    command.set_defaults(run=run_check)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (QuestionError, ModelError, MaterializeError, GateError) as error:
        print(" ".join(str(error).split()))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
