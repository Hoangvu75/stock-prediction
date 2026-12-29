"""Runs the real scripts/snapshot.sh; only dvc, python and stock-prediction are fakes."""

import base64
import os
import subprocess
import sys
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs bash")

SCRIPT = Path(__file__).parents[1] / "scripts" / "snapshot.sh"
SECRET = "secret-for-tests"  # noqa: S105
FAKES = {
    "dvc": 'echo "dvc $1" >>"$CALLS"',
    "python": "echo 2026-03-31",
    "stock-prediction": f"""\
echo "stock-prediction $1 $2" >>"$CALLS"
[[ -z ${{REFUSED:-}} ]] || exit 1
printf %s {SECRET} >"$3\"""",
}


class Checkout:
    """A repository with a change to snapshot, and a bare one as its remote."""

    def __init__(self, folder: Path) -> None:
        self.work, self.remote = folder / "work", folder / "remote.git"
        self.calls, self.commit = folder / "calls", folder / "commit"
        self.temporary = folder / "temporary"
        programs = folder / "bin"
        for path in (self.work, self.temporary, programs):
            path.mkdir()
        for name, body in FAKES.items():
            (programs / name).write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
            (programs / name).chmod(0o700)
        self.env = {
            "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(folder),
            "TMPDIR": str(self.temporary),
            "CALLS": str(self.calls),
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@localhost",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@localhost",
        }
        self.git("init", "--quiet", "--bare", str(self.remote))
        self.git("init", "--quiet")
        self.git("remote", "add", "origin", str(self.remote))
        (self.work / "dvc.lock").write_text("old\n", encoding="utf-8")
        self.git("add", "dvc.lock")
        self.git("commit", "--quiet", "--message", "start")
        (self.work / "dvc.lock").write_text("new\n", encoding="utf-8")

    def run(self, *argv: str, **extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603
            argv,
            cwd=self.work,
            env=self.env | extra,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def git(self, *argv: str) -> str:
        result = self.run("git", *argv)
        assert result.returncode == 0, result.stderr
        return result.stdout

    def snapshot(self, **extra: str) -> subprocess.CompletedProcess[str]:
        result = self.run("bash", str(SCRIPT), str(self.commit), **extra)
        assert SECRET not in result.stdout + result.stderr
        assert SECRET not in (self.work / ".git" / "config").read_text(encoding="utf-8")
        assert list(self.temporary.iterdir()) == []
        return result

    def called(self) -> list[str]:
        return self.calls.read_text(encoding="utf-8").splitlines()

    def assert_tag_arrived(self) -> None:
        commit = self.commit.read_text(encoding="utf-8")
        tags = self.git("ls-remote", "--tags", str(self.remote))
        assert tags == f"{commit}\trefs/tags/data-20260331-{commit[:7]}\n"


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


@pytest.fixture
def refusing_server() -> Iterator[tuple[str, list[str]]]:
    """The URL of a server that accepts no password, and the Authorization headers it got."""
    seen: list[str] = []

    class Refuse(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if header := self.headers["Authorization"]:
                seen.append(header)
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="test"')
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None: ...

    with HTTPServer(("127.0.0.1", 0), Refuse) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}/repo.git", seen
        server.shutdown()
        thread.join()


def test_the_tag_is_pushed_with_a_token_of_the_app(checkout: Checkout) -> None:
    result = checkout.snapshot(GITHUB_APP_ID="123")

    assert result.returncode == 0, result.stderr
    checkout.assert_tag_arrived()
    # The token is asked for after the upload, which can take longer than the token lives
    assert checkout.called() == ["dvc push", "stock-prediction push-token --output"]


@pytest.mark.parametrize("extra", [{}, {"GITHUB_APP_ID": ""}])
def test_without_an_app_the_tag_is_pushed_without_a_token(
    checkout: Checkout, extra: dict[str, str]
) -> None:
    result = checkout.snapshot(**extra)

    assert result.returncode == 0, result.stderr
    checkout.assert_tag_arrived()
    assert checkout.called() == ["dvc push"]


def test_no_tag_is_pushed_when_the_app_gets_no_token(checkout: Checkout) -> None:
    result = checkout.snapshot(GITHUB_APP_ID="123", REFUSED="1")

    assert result.returncode != 0
    assert checkout.git("ls-remote", "--tags", str(checkout.remote)) == ""
    assert not checkout.commit.exists()


def test_git_sends_the_token_and_a_refusal_fails_at_once(
    checkout: Checkout, refusing_server: tuple[str, list[str]]
) -> None:
    url, seen = refusing_server
    # A helper that the script must switch off, or its password would be sent instead
    checkout.git("config", "credential.helper", "!echo username=other; echo password=other; true")

    result = checkout.snapshot(GITHUB_APP_ID="123", GIT_PUSH_URL=url)

    assert result.returncode != 0
    assert "Authentication failed" in result.stderr
    expected = base64.b64encode(f"x-access-token:{SECRET}".encode()).decode()
    assert set(seen) == {f"Basic {expected}"}
