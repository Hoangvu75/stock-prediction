import json
import tomllib
from datetime import date
from pathlib import Path

import pytest

from stock_prediction.moves import command
from tests.moves import BEFORE, RIGHT, ROOT, SESSION, real_question, write_real, write_yaml


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder with small files at the fixed paths, in which the command runs."""
    good = {"id": "good", "at": "2027-03-10 09:40", "title": "Secret", "summary": "XFLY secret"}
    shared = {
        "symbol": "XFLY",
        "move": -6.2,
        "market": {"median": -0.3, "down": 18, "of": 33},
        "news": [good],
    }
    write_yaml(
        tmp_path / "moves/invented.yaml",
        {
            "companies": {"XFLY": {"name": "Biển Xanh", "business": "hàng không"}},
            "session": SESSION,
            "previous_session": BEFORE,
            "questions": [
                {"id": "with-ở", "kind": "cause", "right": ["good"], **shared},
                {"id": "without", "kind": "noise", "right": [], **shared},
            ],
        },
    )
    write_real(tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(capsys: pytest.CaptureFixture[str], *arguments: str) -> list[str]:
    command.main(["grade", *arguments])
    return capsys.readouterr().out.splitlines()


def test_invented_questions_come_before_the_real_ones(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = run(capsys, "--by", "newest")

    assert lines == [
        "ok     with-ở  cause",
        "WRONG  without  noise  cited 1 wrong article(s)",
        "WRONG  aaa-day  cause  missed the reason, cited 1 wrong article(s)",
        "",
        "cause               1 / 2",
        "noise               0 / 1",
        "a reason to find    1 / 2",
        "nothing to find     0 / 1",
        "total               1 / 3",
    ]


def test_a_missed_reason_without_a_wrong_article(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lines = run(capsys, "--by", "nothing", "--only", "real")

    assert lines[0] == "WRONG  aaa-day  cause  missed the reason"


@pytest.mark.parametrize(
    ("only", "ids"), [("invented", ["with-ở", "without"]), ("real", ["aaa-day"])]
)
def test_only_one_file(
    only: str, ids: list[str], repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The file that is not asked for need not exist
    other = {"invented": "real", "real": "invented"}[only]
    (repository / f"moves/{other}.yaml").unlink()

    lines = run(capsys, "--by", "nothing", "--only", only)

    assert [line.split()[1] for line in lines[: len(ids)]] == ids
    assert lines[len(ids)] == ""


@pytest.mark.parametrize("by", ["nothing", "newest"])
def test_no_text_of_the_news_is_printed(
    by: str, repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = repository / "report.json"

    text = "\n".join(run(capsys, "--by", by, "--report", str(report)))

    for secret in ("ecret", "customer", "VN-Index", "ade-up"):
        assert secret not in text
        assert secret not in report.read_text(encoding="utf-8")


def test_the_report_is_the_summary(repository: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = repository / "report.json"

    run(capsys, "--by", "nothing", "--report", str(report))

    text = report.read_text(encoding="utf-8")
    content = json.loads(text)
    assert content["chooser"] == "nothing"
    assert content["failed"] == ["aaa-day", "with-ở"]
    assert text == json.dumps(content, indent=2, ensure_ascii=False) + "\n"


def test_a_mistake_in_a_question_is_one_line(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_real(repository, {**real_question(), "session": date(2027, 3, 13), "right": [RIGHT]})

    with pytest.raises(SystemExit) as exit_info:
        command.main(["grade", "--by", "nothing"])

    assert exit_info.value.code == 1
    expected = "moves/real.yaml: aaa-day: there is no session on 2027-03-13\n"
    assert capsys.readouterr().out == expected


def test_the_script_is_declared() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert project["scripts"]["explain-moves"] == "stock_prediction.moves.command:main"
