# ruff: noqa: S101, S310, S603
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import UTC, date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import drift_report
import numpy as np
import pandas as pd
import pytest

SESSION = "2026-12-25"
OTHER = "2026-12-24"
REPORT = Path(__file__).with_name("drift_report.py")
NAMES = ["ret_5", "ret_60", "market_ret_1"]


def shifted(
    seed: int = 0, extra: float = 1.0, offset: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    reference = rng.normal(0, 1, 200) + offset
    current = reference + extra * float(np.std(reference))
    return current, reference


def write_export(
    folder: Path,
    session: str = SESSION,
    limits: dict[str, float] | None = None,
    verdicts: dict[str, str] | None = None,
    distances: dict[str, float] | None = None,
    version: int = 8,
    extra: float = 1.0,
    offset: float = 0.0,
) -> None:
    limits = limits or dict.fromkeys(NAMES, 2.0)
    verdicts = verdicts or dict.fromkeys(NAMES, "usual")
    distances = distances or dict.fromkeys(NAMES, 1.0)
    current_rows = []
    reference_rows = []
    current_values = {}
    reference_values = {}
    for index, name in enumerate(NAMES):
        current, reference = shifted(index, extra, offset)
        current_values[name] = current
        reference_values[name] = reference
    stocks = [f"S{index:02d}" for index in range(len(next(iter(current_values.values()))))]
    for index, symbol in enumerate(stocks):
        current_rows.append(
            {"symbol": symbol, **{name: float(current_values[name][index]) for name in NAMES}}
        )
        reference_rows.append(
            {
                "symbol": symbol,
                "date": pd.Timestamp("2026-01-02"),
                **{name: float(reference_values[name][index]) for name in NAMES},
            }
        )
    session_dir = folder / session
    session_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(current_rows).to_parquet(session_dir / "session.parquet", index=False)
    pd.DataFrame(
        [
            {
                "feature": name,
                "distance": distances[name],
                "distance_limit": limits[name],
                "spread": 1.0,
                "spread_limit": 0.1,
                "median": 0.0,
                "learned_median": 0.0,
                "verdict": verdicts[name],
                "model_version": version,
            }
            for name in NAMES
        ]
    ).to_parquet(session_dir / "compared.parquet", index=False)
    references = folder / "references"
    references.mkdir(exist_ok=True)
    pd.DataFrame(reference_rows).to_parquet(references / f"{version}.parquet", index=False)


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["DO_NOT_TRACK"] = "1"
    return subprocess.run(
        [sys.executable, str(REPORT), *args],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_until_up(url: str) -> None:
    for _ in range(80):
        try:
            with urllib.request.urlopen(url + "/api/version", timeout=1) as answer:
                if answer.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.25)
    raise AssertionError(f"{url} did not answer")


def get_json(url: str) -> object:
    with urllib.request.urlopen(url, timeout=5) as answer:
        return json.load(answer)


def error_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR]


@pytest.fixture
def ui(tmp_path: Path) -> Iterator[str]:
    port = free_port()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    process = subprocess.Popen(
        [
            str(Path(sys.executable).with_name("evidently")),
            "ui",
            "--workspace",
            str(workspace),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env={**os.environ, "DO_NOT_TRACK": "1", "HOME": str(tmp_path)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        wait_until_up(url)
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


class _BrokenAfterVersion(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return None

    def _send(self, status: int, payload: dict[str, str]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path.startswith("/api/version"):
            self._send(200, {"application": "Evidently UI", "version": "0.7.23", "commit": "test"})
            return
        self._send(500, {"detail": "storage failed"})

    def do_POST(self) -> None:
        self._send(500, {"detail": "storage failed"})

    def do_DELETE(self) -> None:
        self._send(500, {"detail": "storage failed"})


@pytest.fixture
def broken_ui() -> Iterator[str]:
    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), _BrokenAfterVersion)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_thresholds_are_the_given_limits_not_evidently_defaults(tmp_path: Path) -> None:
    write_export(tmp_path, limits={"ret_5": 2.0, "ret_60": 0.5, "market_ret_1": 2.0})
    snapshot = drift_report.snapshot_of(tmp_path, date.fromisoformat(SESSION))
    by_name = {test.name: test.status.value for test in snapshot.tests_results}
    assert by_name["Value Drift for column ret_5"] == "SUCCESS"
    assert by_name["Value Drift for column ret_60"] == "FAIL"
    assert by_name["Value Drift for column market_ret_1"] == "SUCCESS"


def test_unusual_features_are_drawn_first_then_by_relative_distance(tmp_path: Path) -> None:
    write_export(
        tmp_path,
        verdicts={"ret_5": "usual", "ret_60": "far", "market_ret_1": "flat"},
        distances={"ret_5": 1.8, "ret_60": 0.6, "market_ret_1": 0.8},
        limits={"ret_5": 2.0, "ret_60": 0.4, "market_ret_1": 1.0},
    )
    snapshot = drift_report.snapshot_of(tmp_path, date.fromisoformat(SESSION))
    names = [metric["metric_name"] for metric in snapshot.dict()["metrics"]]
    assert names == [
        "ValueDrift(column=ret_60,method=wasserstein,threshold=0.4)",
        "ValueDrift(column=market_ret_1,method=wasserstein,threshold=1.0)",
        "ValueDrift(column=ret_5,method=wasserstein,threshold=2.0)",
    ]


def test_the_version_and_its_reference_come_from_compared(
    tmp_path: Path,
) -> None:
    write_export(tmp_path, version=8, extra=1.0)
    write_export(
        tmp_path,
        version=9,
        extra=0.0,
        offset=5.0,
        limits=dict.fromkeys(NAMES, 0.5),
    )
    snapshot = drift_report.snapshot_of(tmp_path, date.fromisoformat(SESSION))
    assert snapshot._metadata == {"version": "9", "unusual": "none"}
    by_name = {test.name: test.status.value for test in snapshot.tests_results}
    assert by_name["Value Drift for column ret_5"] == "SUCCESS"
    assert by_name["Value Drift for column ret_60"] == "SUCCESS"
    assert by_name["Value Drift for column market_ret_1"] == "SUCCESS"


def test_metadata_names_far_flat_and_none(tmp_path: Path) -> None:
    far = tmp_path / "far"
    write_export(
        far,
        verdicts={"ret_5": "flat", "ret_60": "far", "market_ret_1": "usual"},
        distances={"ret_5": 0.1, "ret_60": 3.0, "market_ret_1": 0.2},
    )
    snapshot = drift_report.snapshot_of(far, date.fromisoformat(SESSION))
    assert snapshot._metadata == {"version": "8", "unusual": "ret_60 far, ret_5 flat"}

    none = tmp_path / "none"
    write_export(none)
    quiet = drift_report.snapshot_of(none, date.fromisoformat(SESSION))
    assert quiet._metadata == {"version": "8", "unusual": "none"}


def test_tags_and_timestamp_are_the_session(tmp_path: Path) -> None:
    write_export(tmp_path)
    snapshot = drift_report.snapshot_of(tmp_path, date.fromisoformat(SESSION))
    assert snapshot._tags == [SESSION]
    assert snapshot._timestamp == datetime(2026, 12, 25, tzinfo=UTC)


def test_html_with_one_session_writes_a_file(tmp_path: Path) -> None:
    write_export(tmp_path)
    html = tmp_path / "report.html"
    result = run_cli(str(tmp_path), "--html", str(html))
    assert result.returncode == 0
    assert html.is_file()
    assert html.stat().st_size > 0
    assert "Traceback" not in result.stderr


def test_html_with_two_sessions_is_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_export(tmp_path, SESSION)
    write_export(tmp_path, OTHER)
    html = tmp_path / "report.html"
    with pytest.raises(SystemExit) as exit_info:
        drift_report.main([str(tmp_path), "--html", str(html)])
    assert exit_info.value.code == 1
    assert "exactly one session" in caplog.text
    assert "Traceback" not in caplog.text
    assert not html.exists()


def test_html_with_session_draws_only_that_day(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_export(tmp_path, SESSION)
    write_export(tmp_path, OTHER)
    html = tmp_path / "report.html"
    drift_report.main([str(tmp_path), "--html", str(html), "--session", OTHER])
    assert html.is_file()
    assert f"{OTHER}:" in caplog.text
    assert f"{SESSION}:" not in caplog.text


def test_an_empty_folder_draws_nothing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    html = tmp_path / "report.html"
    drift_report.main([str(tmp_path), "--html", str(html)])
    assert "nothing to draw" in caplog.text
    assert not html.exists()


def test_a_missing_folder_is_one_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    missing = tmp_path / "absent"
    with pytest.raises(SystemExit) as exit_info:
        drift_report.main([str(missing), "--html", str(tmp_path / "report.html")])
    assert exit_info.value.code == 1
    lines = error_lines(caplog)
    assert len(lines) == 1
    assert missing.name in lines[0]
    assert "\n" not in lines[0]
    assert "Traceback" not in caplog.text


def test_a_missing_file_is_one_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    (tmp_path / SESSION).mkdir()
    with pytest.raises(SystemExit) as exit_info:
        drift_report.main([str(tmp_path), "--html", str(tmp_path / "report.html")])
    assert exit_info.value.code == 1
    lines = error_lines(caplog)
    assert len(lines) == 1
    assert "missing" in lines[0]
    assert "Traceback" not in caplog.text


def test_no_server_is_one_line(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    write_export(tmp_path)
    url = "http://127.0.0.1:1"
    with pytest.raises(SystemExit) as exit_info:
        drift_report.main([str(tmp_path), "--url", url])
    assert exit_info.value.code == 1
    lines = error_lines(caplog)
    assert len(lines) == 1
    assert url in lines[0]
    assert "\n" not in lines[0]
    assert "Traceback" not in caplog.text


def test_a_server_error_after_version_is_one_line(
    broken_ui: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_export(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        drift_report.main([str(tmp_path), "--url", broken_ui])
    assert exit_info.value.code == 1
    lines = error_lines(caplog)
    assert len(lines) == 1
    assert broken_ui in lines[0]
    assert "storage failed" in lines[0]
    assert "\n" not in lines[0]
    assert "Traceback" not in caplog.text


def test_do_not_track_is_set_when_evidently_is_imported() -> None:
    env = os.environ.copy()
    env.pop("DO_NOT_TRACK", None)
    probe = (
        "import os, sys; "
        "os.environ.pop('DO_NOT_TRACK', None); "
        "import drift_report; "
        "import evidently; "
        "sys.stdout.write(os.environ.get('DO_NOT_TRACK', ''))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=REPORT.parent,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "1"


def test_the_ui_keeps_one_report_per_session_and_ignores_a_longer_project_name(
    ui: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from evidently.ui.workspace import RemoteWorkspace

    caplog.set_level(logging.INFO)
    workspace = RemoteWorkspace(ui)
    longer = workspace.create_project("Archive of Features of every evening")
    export = tmp_path / "export"
    write_export(export, OTHER)
    write_export(
        export, SESSION, verdicts={"ret_5": "usual", "ret_60": "far", "market_ret_1": "usual"}
    )

    drift_report.main([str(export), "--url", ui])

    projects = workspace.list_projects()
    named = [project for project in projects if project.name == "Features of every evening"]
    assert len(named) == 1
    project = named[0]
    listed = get_json(f"{ui}/api/projects/{project.id}/snapshots")
    assert isinstance(listed, list)
    assert len(listed) == 2
    tags = sorted(tag for row in listed for tag in row["tags"])
    assert tags == [OTHER, SESSION]
    longer_listed = get_json(f"{ui}/api/projects/{longer.id}/snapshots")
    assert longer_listed == []
    for row in listed:
        datasets = row["links"]["datasets"]
        assert datasets["input"]["reference"] is None
        assert datasets["input"]["current"] is None
        assert datasets["output"]["reference"] is None
        assert datasets["output"]["current"] is None
    assert f"{SESSION} sent to {ui}" in caplog.text
    assert "replaced the earlier report" not in caplog.text

    write_export(
        export,
        SESSION,
        verdicts={"ret_5": "flat", "ret_60": "usual", "market_ret_1": "usual"},
    )
    caplog.clear()
    drift_report.main([str(export), "--url", ui, "--session", SESSION])
    listed = get_json(f"{ui}/api/projects/{project.id}/snapshots")
    assert isinstance(listed, list)
    assert len(listed) == 2
    current = next(row for row in listed if SESSION in row["tags"])
    assert current["metadata"]["unusual"] == "ret_5 flat"
    older = next(row for row in listed if OTHER in row["tags"])
    assert older["metadata"]["unusual"] == "none"
    assert f"{SESSION} sent to {ui}, replaced the earlier report" in caplog.text
    for row in listed:
        datasets = row["links"]["datasets"]
        assert datasets["input"]["reference"] is None
        assert datasets["input"]["current"] is None
        assert datasets["output"]["reference"] is None
        assert datasets["output"]["current"] is None
