import json
import tomllib
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest
import yaml

from stock_prediction.moves import command, model
from tests.moves import (
    BEFORE,
    RIGHT,
    ROOT,
    SESSION,
    news_table,
    real_question,
    write_real,
    write_table,
    write_yaml,
)
from tests.moves.fake_ollama import FakeOllama, write_model_files
from tests.moves.test_gate import write_version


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


def serve(server: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Let the command reach this server only, and return the addresses that it asks for."""
    real_client = httpx.Client
    addresses: list[str] = []

    def fake_client(base_url: str) -> httpx.Client:
        addresses.append(base_url)
        return real_client(transport=httpx.MockTransport(server.handle), base_url=base_url)

    monkeypatch.setattr(httpx, "Client", fake_client)
    monkeypatch.setattr(model._send.retry, "sleep", lambda _: None)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    return addresses


def failure(capsys: pytest.CaptureFixture[str], *arguments: str) -> str:
    with pytest.raises(SystemExit) as exit_info:
        command.main(arguments)
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert out.count("\n") == 1
    return out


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


def test_a_language_model_is_graded(
    repository: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_model_files(repository)
    server = FakeOllama((1, "secret"))
    addresses = serve(server, monkeypatch)
    report = repository / "report.json"

    lines = run(capsys, "--by", "model", "--report", str(report))

    assert lines[:3] == [
        "ok     with-ở  cause",
        "WRONG  without  noise  cited 1 wrong article(s)",
        "ok     aaa-day  cause",
    ]
    content = json.loads(report.read_text(encoding="utf-8"))
    assert (content["chooser"], content["model"], content["passed"]) == ("model", "made-up:1b", 2)
    # The words are not in the article of the real question
    assert content["corrections"] == 1
    assert addresses == ["http://localhost:11434"]
    # The check comes first, and few articles need no search
    assert [sent.url.path for sent in server.requests] == ["/api/tags", *["/api/chat"] * 3]
    assert "ecret" not in "\n".join(lines) + report.read_text(encoding="utf-8")


def test_the_address_of_the_server_comes_from_the_environment(
    repository: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write_model_files(repository)
    addresses = serve(FakeOllama(), monkeypatch)
    monkeypatch.setenv("OLLAMA_URL", "http://gpu.test:1234")

    run(capsys, "--by", "model")

    assert addresses == ["http://gpu.test:1234"]


@pytest.mark.parametrize("by", ["nothing", "newest"])
def test_the_others_need_no_model(
    by: str, repository: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    addresses = serve(FakeOllama(), monkeypatch)
    report = repository / "report.json"

    run(capsys, "--by", by, "--report", str(report))

    assert addresses == []
    assert "model" not in json.loads(report.read_text(encoding="utf-8"))


def test_a_mistake_about_the_model_is_one_line(
    repository: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    server = FakeOllama(broken={"/api/chat": httpx.Response(500, text="Secret")})
    serve(server, monkeypatch)
    assert "cannot read moves/settings.yaml" in failure(capsys, "grade", "--by", "model")

    write_model_files(repository)
    assert failure(capsys, "grade", "--by", "model") == "/api/chat: status 500\n"

    server.digests.clear()
    assert "ollama pull made-up:1b" in failure(capsys, "grade", "--by", "model")

    monkeypatch.setenv("OLLAMA_URL", "localhost:11434")
    assert "must start with http://" in failure(capsys, "grade", "--by", "model")


@pytest.fixture
def stored(repository: Path) -> Path:
    """The prices of two sessions and the news of the second one, at the default paths."""
    closes = {"AAA": (100.0, 95.0), "BBB": (100.0, 99.0), "CCC": (100.0, 100.0)}
    rows = [
        (pd.Timestamp(day), symbol, close)
        for symbol, of_symbol in closes.items()
        for day, close in zip((BEFORE, SESSION), of_symbol, strict=True)
    ]
    prices = pd.DataFrame(rows, columns=["date", "symbol", "close"])
    write_table(repository / "data/raw/prices_dnse.parquet", prices)
    write_table(repository / f"data/news/{SESSION}.parquet", news_table())
    write_model_files(repository)
    return repository


def test_why_with_a_reason(
    stored: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(FakeOllama((1, "its LARGEST customer")), monkeypatch)

    command.main(["why", "aaa"])

    assert (
        capsys.readouterr().out
        == f"""\
AAA giảm 5,0% trong phiên 10/03/2027. VN30: trung vị giảm 1,0%, 2 trên 3 mã giảm.

Tin có thể là lý do:
- "its LARGEST customer"
  AAA loses its largest customer (alpha.test, 10/03 09:00)
  {RIGHT}

Đây là tin có thể liên quan, không phải lý do được chứng minh.
Đã đọc 3 tin.
"""
    )


def test_why_applies_the_rules_to_the_model(
    stored: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(FakeOllama((9, "customer"), (1, "almost all customers")), monkeypatch)

    command.main(["why", "AAA", "--session", str(SESSION)])

    out = capsys.readouterr().out
    assert '- "AAA loses its largest customer"\n' in out
    assert "almost all" not in out


def test_why_without_a_reason(
    stored: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(FakeOllama(), monkeypatch)

    command.main(["why", "CCC"])

    assert (
        capsys.readouterr().out
        == """\
CCC không đổi trong phiên 10/03/2027. VN30: trung vị giảm 1,0%, 2 trên 3 mã giảm.

Không tìm thấy tin nào giải thích được mức thay đổi này.
Đã đọc 3 tin.
"""
    )


def test_why_reads_the_places_that_are_asked_for(
    stored: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(FakeOllama(), monkeypatch)
    (stored / "data/news").rename(stored / "other")
    (stored / "data/raw/prices_dnse.parquet").rename(stored / "prices.parquet")

    command.main(["why", "AAA", "--news", "other", "--prices", "prices.parquet"])

    assert capsys.readouterr().out.endswith("Đã đọc 3 tin.\n")


def test_a_mistake_about_why_is_one_line(
    stored: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_ENDPOINT_URL_S3", raising=False)

    assert "save-news --to empty" in failure(capsys, "why", "AAA", "--news", "empty")
    assert "AWS_ENDPOINT_URL_S3" in failure(capsys, "why", "AAA", "--news", "s3://bucket/news")


@pytest.fixture
def main_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout of main in which `b` fails. The command runs next to it, in `new`."""
    write_version(tmp_path / "new", ["b"])
    monkeypatch.chdir(tmp_path / "new")
    return write_version(tmp_path / "old", ["b"])


def test_check_passes_if_the_score_is_not_worse(
    main_version: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_version(Path(), ["a"])

    command.main(["check", "--main", str(main_version)])

    out = capsys.readouterr().out
    assert out.endswith("| 2 | 2 |\n\n**Not worse.** Now wrong: `a`. Now right: `b`.\n")


def test_check_refuses_a_worse_score_and_appends_the_summary(
    main_version: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_version(Path(), ["a", "b", "c"])
    summary = Path("summary.md")
    summary.write_text("Of the step before\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        command.main(["check", "--main", str(main_version), "--summary", str(summary)])

    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert out.endswith("**Worse.** Now wrong: `a`, `c`.\n")
    assert summary.read_text(encoding="utf-8") == "Of the step before\n" + out


def test_check_does_not_compare_an_outdated_score(
    main_version: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for path in ("moves/real.yaml", "moves/prompt.txt"):
        Path(path).write_text("Secret", encoding="utf-8")

    # Not even the folder of main is looked at
    for folder in (str(main_version), "missing"):
        out = failure(capsys, "check", "--main", folder, "--summary", "summary.md")
        assert out == (
            "The score in moves/report.json is not of this version. "
            "Changed since: moves/prompt.txt, moves/real.yaml. "
            "Run on a machine with a graphics card: uv run dvc repro moves/dvc.yaml\n"
        )
    assert not Path("summary.md").exists()


def test_check_without_a_score_on_main(
    main_version: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (main_version / "moves/report.json").unlink()

    command.main(["check", "--main", str(main_version)])

    out = capsys.readouterr().out
    assert out == "There is nothing to compare with: main has no moves/report.json\n"


def test_a_mistake_about_check_is_one_line(
    main_version: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert failure(capsys, "check", "--main", "missing") == "missing is not a folder\n"

    (main_version / "moves/real.yaml").write_text("questions: [Secret", encoding="utf-8")
    out = failure(capsys, "check", "--main", str(main_version))
    assert out == f"cannot read {main_version}/moves/real.yaml: ParserError\n"


def test_check_prints_nothing_of_an_article(
    main_version: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_version(Path(), ["d"], invented=["a", "d"])
    assert "Secret" in Path("moves/invented.yaml").read_text(encoding="utf-8")

    command.main(["check", "--main", str(main_version), "--summary", "summary.md"])

    out = capsys.readouterr().out
    assert "New questions: 1, passed: 0.\n\nNo longer asked: `b`.\n" in out
    assert "Secret" not in out + Path("summary.md").read_text(encoding="utf-8")


def test_the_score_belongs_to_every_file_that_it_depends_on() -> None:
    pipeline = yaml.safe_load((ROOT / "moves/dvc.yaml").read_text(encoding="utf-8"))
    [stage] = pipeline["stages"].values()
    deps = stage["deps"]

    for path in deps:
        # The news and the prices are not in Git, but their hashes are
        in_git = f"{path}.dvc" if path.endswith(".parquet") else path
        assert (ROOT / "moves" / stage["wdir"] / in_git).is_file(), path
    modules = {path.name for path in (ROOT / "src/stock_prediction/moves").glob("*.py")}
    used = {Path(path).name for path in deps if path.startswith("src/stock_prediction/moves/")}
    assert used == modules - {"__init__.py", "command.py", "gate.py", "why.py"}
    settings = {str(command.SETTINGS), str(command.PROMPT), str(command.INVENTED)}
    settings |= {str(command.REAL), str(command.COMPANIES), str(command.UNIVERSE)}
    assert settings | {str(command.NEWS), str(command.SESSIONS)} <= set(deps)


def test_the_script_is_declared() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert project["scripts"]["explain-moves"] == "stock_prediction.moves.command:main"
