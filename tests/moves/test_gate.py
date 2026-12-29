import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from stock_prediction.moves.gate import Comparison, GateError, compare, describe, outdated
from tests.moves import ROOT, write_yaml

CMD = "explain-moves grade --by model"
PROMPT = "moves/prompt.txt"
NEWS = "data/moves/news.parquet"
REPORT = "moves/report.json"
DEPS = ("moves/invented.yaml", "moves/real.yaml", PROMPT, NEWS)


def md5(content: bytes) -> str:
    return hashlib.md5(content, usedforsecurity=False).hexdigest()


def write_version(
    root: Path,
    failed: Sequence[str] = (),
    invented: Sequence[str] = ("a", "b"),
    real: Sequence[str] = ("c",),
) -> Path:
    """A version of the repository whose score is up to date. Its news is not there, as in CI."""
    for name, ids in (("invented", invented), ("real", real)):
        questions = [{"id": id_, "news": [{"title": "Secret"}]} for id_ in ids]
        write_yaml(root / f"moves/{name}.yaml", {"questions": questions})
    (root / PROMPT).write_bytes(b"Why?\n")
    write_yaml(root / f"{NEWS}.dvc", {"outs": [{"md5": md5(b"news"), "path": "news.parquet"}]})
    count = len(invented) + len(real)
    report = {"questions": count, "passed": count - len(failed), "failed": list(failed)}
    (root / REPORT).write_text(json.dumps(report), encoding="utf-8")
    metrics = [{REPORT: {"cache": False}}]
    stage = {"wdir": "..", "cmd": CMD, "deps": list(DEPS), "metrics": metrics}
    write_yaml(root / "moves/dvc.yaml", {"stages": {"grade": stage}})
    lock(root)
    return root


def lock(root: Path) -> None:
    """What `dvc repro` would write."""

    def entry(path: str) -> dict[str, str]:
        content = b"news" if path == NEWS else (root / path).read_bytes()
        return {"path": path, "hash": "md5", "md5": md5(content)}

    stage = {"cmd": CMD, "deps": [entry(path) for path in DEPS], "outs": [entry(REPORT)]}
    write_yaml(root / "moves/dvc.lock", {"schema": "2.0", "stages": {"grade": stage}})


def edit(path: Path, change: Callable[[Any], object]) -> None:
    """Change the stage `grade` of a file of DVC."""
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(content["stages"]["grade"])
    write_yaml(path, content)


@pytest.fixture
def version(tmp_path: Path) -> Path:
    return write_version(tmp_path / "new")


def test_the_score_of_this_repository_is_of_this_version() -> None:
    # Fails after a change without `uv run dvc repro moves/dvc.yaml`
    assert outdated(ROOT) == []


def test_nothing_is_outdated_right_after_a_run(version: Path) -> None:
    assert outdated(version) == []


@pytest.mark.parametrize("path", [PROMPT, "moves/real.yaml", REPORT])
def test_a_changed_file_is_outdated(path: str, version: Path) -> None:
    with (version / path).open("ab") as file:
        file.write(b" ")

    assert outdated(version) == [path]


@pytest.mark.parametrize("path", [PROMPT, REPORT, f"{NEWS}.dvc"])
def test_a_missing_file_is_outdated(path: str, version: Path) -> None:
    (version / path).unlink()

    assert outdated(version) == [path.removesuffix(".dvc")]


def test_other_line_ends_are_another_content(version: Path) -> None:
    (version / PROMPT).write_bytes(b"Why?\r\n")
    assert outdated(version) == [PROMPT]

    # The hash is of the bytes as they are, so a run with these line ends is up to date
    lock(version)
    assert outdated(version) == []


def test_changed_data_is_outdated(version: Path) -> None:
    write_yaml(version / f"{NEWS}.dvc", {"outs": [{"md5": md5(b"newer"), "path": "news.parquet"}]})
    assert outdated(version) == [NEWS]

    # The data that the score was made with is still there, but Git no longer stands for it
    (version / NEWS).write_bytes(b"news")
    assert outdated(version) == [NEWS]


def test_local_data_that_git_does_not_hold_is_ignored(version: Path) -> None:
    (version / NEWS).write_bytes(b"other news")

    assert outdated(version) == []


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize(
    ("file", "section"),
    [("dvc.yaml", "deps"), ("dvc.yaml", "metrics"), ("dvc.lock", "deps"), ("dvc.lock", "outs")],
)
def test_a_path_in_only_one_of_the_two_files_is_outdated(
    file: str, section: str, exists: bool, version: Path
) -> None:
    if exists:
        (version / "extra").write_bytes(b"extra")
    entry = "extra" if file == "dvc.yaml" else {"path": "extra", "md5": md5(b"extra")}

    edit(version / "moves" / file, lambda stage: stage[section].append(entry))

    assert outdated(version) == ["extra"]


def test_another_command_is_outdated(version: Path) -> None:
    edit(version / "moves/dvc.yaml", lambda stage: stage.update(cmd=f"{CMD} --only real"))

    assert outdated(version) == ["moves/dvc.yaml"]


def test_every_outdated_path_is_named_once_and_in_order(version: Path) -> None:
    for path in (REPORT, PROMPT):
        (version / path).write_bytes(b"{}")
    edit(version / "moves/dvc.yaml", lambda stage: stage.update(cmd="other"))

    assert outdated(version) == ["moves/dvc.yaml", PROMPT, REPORT]


@pytest.mark.parametrize("path", ["moves/dvc.yaml", "moves/dvc.lock", f"{NEWS}.dvc"])
@pytest.mark.parametrize("content", [b"a: [Secret", b"\xff", b"", b"[]", b"stages: {}\nouts: []"])
def test_a_broken_file_of_dvc_is_an_error(path: str, content: bytes, version: Path) -> None:
    (version / path).write_bytes(content)

    with pytest.raises(GateError, match=path) as error:
        outdated(version)

    assert "Secret" not in str(error.value)


@pytest.mark.parametrize("path", ["moves/dvc.yaml", "moves/dvc.lock"])
def test_a_missing_file_of_dvc_is_an_error(path: str, version: Path) -> None:
    (version / path).unlink()

    with pytest.raises(GateError, match=f"cannot read .*{path}: FileNotFoundError"):
        outdated(version)


def test_a_folder_in_place_of_a_file_is_an_error(version: Path) -> None:
    (version / PROMPT).unlink()
    (version / PROMPT).mkdir()

    with pytest.raises(GateError, match=f"cannot read .*{PROMPT}: IsADirectoryError"):
        outdated(version)


def versions(tmp_path: Path, old: Sequence[str], new: Sequence[str]) -> Comparison:
    """Compare two versions with the same questions, given those that fail."""
    return compare(write_version(tmp_path / "old", old), write_version(tmp_path / "new", new))


@pytest.mark.parametrize(
    ("old", "new", "worse", "better", "before", "now", "refused"),
    [
        ("", "", "", "", 3, 3, False),
        ("a", "a", "", "", 2, 2, False),
        ("", "c", "c", "", 3, 2, False),
        ("", "cb", "bc", "", 3, 1, True),
        ("c", "", "", "c", 2, 3, False),
        ("a", "c", "c", "a", 2, 2, False),
        ("a", "cb", "bc", "a", 2, 1, False),
    ],
)
def test_questions_of_both_versions(
    old: str,
    new: str,
    worse: str,
    better: str,
    before: int,
    now: int,
    refused: bool,
    tmp_path: Path,
) -> None:
    result = versions(tmp_path, old, new)

    assert result == Comparison(tuple(better), tuple(worse), {}, (), before, now, 3)
    assert result.is_worse is refused


def test_new_questions_never_count_against_a_change(tmp_path: Path) -> None:
    old = write_version(tmp_path / "old", "a")
    new = write_version(tmp_path / "new", "axy", real="cyx")

    result = compare(old, new)

    assert result == Comparison((), (), {"x": False, "y": False}, (), 2, 2, 3)
    assert not result.is_worse


def test_new_questions_do_not_make_up_for_worse_ones(tmp_path: Path) -> None:
    old = write_version(tmp_path / "old")
    new = write_version(tmp_path / "new", "ab", real="cxy")

    result = compare(old, new)

    assert result == Comparison((), ("a", "b"), {"x": True, "y": True}, (), 3, 1, 3)
    assert result.is_worse


def test_removed_questions_are_named_and_not_counted(tmp_path: Path) -> None:
    old = write_version(tmp_path / "old", "b")
    new = write_version(tmp_path / "new", invented="a", real="")

    result = compare(old, new)

    assert result == Comparison((), (), {}, ("b", "c"), 1, 1, 1)
    assert not result.is_worse


def test_a_question_can_move_to_the_other_file(tmp_path: Path) -> None:
    old = write_version(tmp_path / "old")
    new = write_version(tmp_path / "new", invented="a", real="bc")

    assert compare(old, new) == Comparison((), (), {}, (), 3, 3, 3)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"failed": ["a", "gone"], "passed": 1}, "failed, but not a question: gone"),
        ({"questions": 4}, "3 of 4 questions passed, but it must be 3 of 3"),
        ({"passed": 2}, "2 of 3 questions passed, but it must be 3 of 3"),
        ({"failed": ["a", "a"], "passed": 1}, "1 of 3 questions passed, but it must be 2 of 3"),
        ({"failed": None}, "failed is missing or not of type list"),
        ({"passed": "3"}, "passed is missing or not of type int"),
        ({"questions": True}, "questions is missing or not of type int"),
    ],
)
@pytest.mark.parametrize("side", ["old", "new"])
def test_a_report_that_does_not_fit_its_questions(
    side: str, change: dict[str, object], message: str, tmp_path: Path
) -> None:
    old, new = write_version(tmp_path / "old"), write_version(tmp_path / "new")
    report = tmp_path / side / REPORT
    content = json.loads(report.read_text(encoding="utf-8"))
    report.write_text(json.dumps({**content, **change}), encoding="utf-8")

    with pytest.raises(GateError, match=f"{side}/{REPORT}: .*{message}"):
        compare(old, new)


def test_the_same_id_in_both_files_is_an_error(tmp_path: Path) -> None:
    old = write_version(tmp_path / "old")
    new = write_version(tmp_path / "new", invented="ab", real="bc")

    with pytest.raises(GateError, match="new/moves: question more than once: b"):
        compare(old, new)


@pytest.mark.parametrize("path", ["moves/invented.yaml", "moves/real.yaml", REPORT])
@pytest.mark.parametrize(
    "content", [None, b'{"a": "Secret', b"\xff", b"[]", b'{"questions": [{"title": "Secret"}]}']
)
def test_a_missing_or_broken_file_is_an_error(
    path: str, content: bytes | None, version: Path, tmp_path: Path
) -> None:
    old = write_version(tmp_path / "old")
    if content is None:
        (version / path).unlink()
    else:
        (version / path).write_bytes(content)

    with pytest.raises(GateError, match=path) as error:
        compare(old, version)

    assert "Secret" not in str(error.value)


WORSE = Comparison(("d",), ("a", "b", "c", "x"), {}, (), 34, 31, 36)


def test_the_comparison_in_markdown() -> None:
    assert (
        describe(WORSE)
        == """\
## Explanations of price moves

| | main | this pull request |
| --- | --- | --- |
| passed, of the 36 questions both have | 34 | 31 |

**Worse.** Now wrong: `a`, `b`, `c`, `x`. Now right: `d`."""
    )


@pytest.mark.parametrize(
    ("result", "last"),
    [
        (replace(WORSE, better=(), worse=("a", "b"), now=32), "**Worse.** Now wrong: `a`, `b`."),
        (
            replace(WORSE, better=(), worse=("a",), now=33),
            "**A little lower, which a harmless change can do too.** Now wrong: `a`.",
        ),
        (replace(WORSE, worse=(), now=35), "**Better.** Now right: `d`."),
        (replace(WORSE, worse=("a",), now=34), "**Not worse.** Now wrong: `a`. Now right: `d`."),
        (replace(WORSE, better=(), worse=(), now=34), "**Not worse.**"),
    ],
)
def test_the_verdict(result: Comparison, last: str) -> None:
    assert describe(result).splitlines()[-1] == last


def test_new_and_removed_questions_have_a_line_each() -> None:
    result = replace(WORSE, new={"n": True, "o": False, "p": True}, removed=("r", "s"))

    # The empty lines keep them apart in Markdown
    assert describe(result).splitlines()[-4:] == [
        "",
        "New questions: 3, passed: 2.",
        "",
        "No longer asked: `r`, `s`.",
    ]
