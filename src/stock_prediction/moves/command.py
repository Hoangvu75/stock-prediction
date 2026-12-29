"""Command line entry point of `explain-moves`, run in the root of the repository.

The logs of CI are public and the news belongs to the newspapers, so no title or summary is printed.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from stock_prediction.moves.explain import Chooser
from stock_prediction.moves.grade import Grade, grade, newest_mention, say_nothing, summary
from stock_prediction.moves.questions import Case, QuestionError, load_invented, load_real

INVENTED = Path("moves/invented.yaml")
REAL = Path("moves/real.yaml")
COMPANIES = Path("config/companies.yaml")
UNIVERSE = Path("config/universe.yaml")
NEWS = Path("data/moves/news.parquet")
SESSIONS = Path("data/moves/sessions.parquet")

CHOOSERS: dict[str, Chooser] = {"nothing": say_nothing, "newest": newest_mention}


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
    grades = grade(_cases(args.only), CHOOSERS[args.by])
    for result in grades:
        print(_line(result))
    totals = summary(args.by, grades)
    print(f"\n{_table(totals)}")
    if args.report is not None:
        text = json.dumps(totals, indent=2, ensure_ascii=False)
        args.report.write_text(text + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="explain-moves")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("grade", help="grade explanations of price moves")
    command.add_argument("--by", choices=CHOOSERS, required=True, help="who chooses the articles")
    command.add_argument("--only", choices=("invented", "real"), help="default: both files")
    command.add_argument("--report", type=Path, metavar="FILE", help="write the result as JSON")
    command.set_defaults(run=run_grade)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except QuestionError as error:
        print(" ".join(str(error).split()))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
