"""Command line entry point of `explain-moves`, run in the root of the repository.

The logs of CI are public and the news belongs to the newspapers, so `grade` prints no title or
summary. `why` is for a person at a terminal and quotes them.
"""

import argparse
import json
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from stock_prediction.moves.explain import Chooser, explain
from stock_prediction.moves.grade import Grade, grade, newest_mention, say_nothing, summary
from stock_prediction.moves.model import LanguageModel, ModelError, Ollama, Prompt, Settings
from stock_prediction.moves.questions import Case, QuestionError, load_invented, load_real
from stock_prediction.moves.why import describe, load_question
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
def _language_model() -> Iterator[LanguageModel]:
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
        yield LanguageModel(settings, prompt, ollama)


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


def run_why(args: argparse.Namespace) -> None:
    question = load_question(args.symbol, args.session, args.news, args.prices, COMPANIES, UNIVERSE)
    with _language_model() as choose:
        answer = explain(question, choose)
    print(describe(question, answer))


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
    command.set_defaults(run=run_why)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (QuestionError, ModelError, MaterializeError) as error:
        print(" ".join(str(error).split()))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
