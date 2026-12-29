"""Refuse a change that makes the explanations worse, without the language model.

The model needs a graphics card, so the score is made elsewhere and committed. Two things can be
checked anywhere: that the score belongs to these files, and that it is not lower than on main.

The result ends in a public log, so an error never quotes what is in a file.
"""

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from stock_prediction.moves.questions import _twice

PIPELINE = Path("moves/dvc.yaml")
LOCK = Path("moves/dvc.lock")
REPORT = Path("moves/report.json")
QUESTIONS = (Path("moves/invented.yaml"), Path("moves/real.yaml"))
STAGE = "grade"
# The same prompt in other words, or with 8 or 12 articles instead of 10, passed 34 or 35 of 36
# questions. So one question less proves nothing, and refusing it would refuse harmless changes.
TOLERATED = 1


class GateError(Exception):
    """A file that the check needs is missing or cannot be used."""


@dataclass(frozen=True)
class Comparison:
    """`before` and `now` count what passed among the `questions` that both versions have.

    `new` tells of each question that main does not have whether it passes.
    """

    better: tuple[str, ...]
    worse: tuple[str, ...]
    new: Mapping[str, bool]
    removed: tuple[str, ...]
    before: int
    now: int
    questions: int

    @property
    def is_worse(self) -> bool:
        """New questions do not count, otherwise nobody would add hard ones."""
        return self.before - self.now > TOLERATED


def outdated(root: Path) -> list[str]:
    """The paths whose content is not the one that the score was made with."""
    wanted, used = _stage(root / PIPELINE), _stage(root / LOCK)
    changed: set[str] = set()
    if wanted.get("cmd") != used.get("cmd"):
        changed.add(str(PIPELINE))
    # The lock calls everything that a stage writes an out
    for section, locked in (("deps", "deps"), ("metrics", "outs")):
        names = {_name(entry) for entry in _get(wanted, section, list, root / PIPELINE)}
        hashes = {
            _get(entry, "path", str, root / LOCK): _get(entry, "md5", str, root / LOCK)
            for entry in _get(used, locked, list, root / LOCK)
        }
        changed |= names ^ hashes.keys()
        changed |= {name for name in names & hashes.keys() if _md5(root / name) != hashes[name]}
    return sorted(changed)


def compare(old_root: Path, new_root: Path) -> Comparison:
    old, new = _results(old_root), _results(new_root)
    both = sorted(old.keys() & new.keys())
    return Comparison(
        better=tuple(name for name in both if new[name] and not old[name]),
        worse=tuple(name for name in both if old[name] and not new[name]),
        new={name: new[name] for name in sorted(new.keys() - old.keys())},
        removed=tuple(sorted(old.keys() - new.keys())),
        before=sum(old[name] for name in both),
        now=sum(new[name] for name in both),
        questions=len(both),
    )


def describe(result: Comparison) -> str:
    """The comparison in Markdown, with nothing but ids and numbers."""
    changes = [f"**{_verdict(result)}.**"]
    if result.worse:
        changes.append(f"Now wrong: {_quoted(result.worse)}.")
    if result.better:
        changes.append(f"Now right: {_quoted(result.better)}.")
    asked = f"passed, of the {result.questions} questions both have"
    lines = [
        "## Explanations of price moves",
        "",
        "| | main | this pull request |",
        "| --- | --- | --- |",
        f"| {asked} | {result.before} | {result.now} |",
        "",
        " ".join(changes),
    ]
    if result.new:
        lines += ["", f"New questions: {len(result.new)}, passed: {sum(result.new.values())}."]
    # Always named, because removing a question is a way to hide that it fails
    if result.removed:
        lines += ["", f"No longer asked: {_quoted(result.removed)}."]
    return "\n".join(lines)


def _verdict(result: Comparison) -> str:
    if result.is_worse:
        return "Worse"
    if result.now < result.before:
        return "A little lower, which a harmless change can do too"
    return "Better" if result.now > result.before else "Not worse"


def _stage(path: Path) -> dict[str, object]:
    stages = _get(_read(path, yaml.safe_load), "stages", dict, path)
    return _get(stages, STAGE, dict, path)


def _name(entry: object) -> str:
    """DVC writes a path with options as a mapping with one key."""
    return str(next(iter(entry), "")) if isinstance(entry, dict) else str(entry)


def _md5(path: Path) -> str | None:
    """The hash of the content that Git stands for, or None if there is nothing at this path."""
    pointer = path.with_name(f"{path.name}.dvc")
    # First, because the data next to it is not in Git and can be of any version
    if pointer.exists():
        outs = _get(_read(pointer, yaml.safe_load), "outs", list, pointer)
        if len(outs) != 1:
            raise GateError(f"{pointer}: must have one out, not {len(outs)}")
        return _get(outs[0], "md5", str, pointer)
    if not path.exists():
        return None
    try:
        content = path.read_bytes()
    except OSError as error:
        raise GateError(f"cannot read {path}: {type(error).__name__}") from error
    return hashlib.md5(content, usedforsecurity=False).hexdigest()


def _results(root: Path) -> dict[str, bool]:
    """Whether each question passed, after a check that the report is about these questions."""
    ids: list[str] = []
    for path in (root / name for name in QUESTIONS):
        questions = _get(_read(path, yaml.safe_load), "questions", list, path)
        ids += [_get(question, "id", str, path) for question in questions]
    if twice := _twice(ids):
        raise GateError(f"{root / 'moves'}: question more than once: {', '.join(twice)}")

    report = root / REPORT
    raw = _read(report, json.loads)
    failed = {str(name) for name in _get(raw, "failed", list, report)}
    if unknown := sorted(failed - set(ids)):
        raise GateError(f"{report}: failed, but not a question: {', '.join(unknown)}")
    found = (_get(raw, "passed", int, report), _get(raw, "questions", int, report))
    expected = (len(ids) - len(failed), len(ids))
    if found != expected:
        raise GateError(
            f"{report}: says that {found[0]} of {found[1]} questions passed, "
            f"but it must be {expected[0]} of {expected[1]}"
        )
    return {name: name not in failed for name in ids}


def _read(path: Path, parse: Callable[[str], object]) -> object:
    try:
        return parse(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError) as error:
        # Only the type, because a parser quotes the line that it cannot read
        raise GateError(f"cannot read {path}: {type(error).__name__}") from error


def _get[T](raw: object, name: str, kind: type[T], where: Path) -> T:
    """One field, whatever else is there: main can be older than this code."""
    value = raw.get(name) if isinstance(raw, dict) else None
    # For Python True is an int
    if not isinstance(value, kind) or isinstance(value, bool):
        raise GateError(f"{where}: {name} is missing or not of type {kind.__name__}")
    return value


def _quoted(names: Iterable[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)
