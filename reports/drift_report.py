"""Draw the two distributions of each compared feature of an exported session."""

import os

# Evidently reports usage unless this is set before it is imported
os.environ["DO_NOT_TRACK"] = "1"

import argparse
import logging
import sys
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.errors import EvidentlyError
from evidently.metrics import ValueDrift
from evidently.ui.workspace import RemoteWorkspace
from requests import RequestException

logger = logging.getLogger("drift_report")

PROJECT = "Features of every evening"


class ReportError(Exception):
    """The folder, a file, or the Evidently UI cannot be used."""


def sessions_in(folder: Path) -> list[date]:
    found: list[date] = []
    for path in folder.iterdir():
        if not path.is_dir():
            continue
        try:
            found.append(date.fromisoformat(path.name))
        except ValueError:
            continue
    return sorted(found)


def ordered(compared: pd.DataFrame) -> pd.DataFrame:
    """Unusual features first, then the largest distance compared with its limit."""
    ratio = compared["distance"] / compared["distance_limit"]
    unusual = compared["verdict"] != "usual"
    ranked = compared.assign(_unusual=unusual, _ratio=ratio)
    ranked = ranked.sort_values(["_unusual", "_ratio"], ascending=[False, False], kind="mergesort")
    return ranked.drop(columns=["_unusual", "_ratio"])


def unusual_text(compared: pd.DataFrame) -> str:
    rows = ordered(compared)
    unusual = rows.loc[rows["verdict"] != "usual"]
    if unusual.empty:
        return "none"
    return ", ".join(f"{row.feature} {row.verdict}" for row in unusual.itertuples())


def snapshot_of(folder: Path, session: date) -> Any:
    session_dir = folder / session.isoformat()
    compared_path = session_dir / "compared.parquet"
    current_path = session_dir / "session.parquet"
    if not compared_path.is_file():
        raise ReportError(f"{compared_path} is missing")
    if not current_path.is_file():
        raise ReportError(f"{current_path} is missing")
    compared = ordered(pd.read_parquet(compared_path))
    version = int(compared["model_version"].iloc[0])
    reference_path = folder / "references" / f"{version}.parquet"
    if not reference_path.is_file():
        raise ReportError(f"{reference_path} is missing")
    current = pd.read_parquet(current_path)
    reference = pd.read_parquet(reference_path)
    names = [str(name) for name in compared["feature"]]
    definition = DataDefinition(numerical_columns=names)
    metrics = [
        ValueDrift(
            column=str(row.feature),
            method="wasserstein",
            threshold=float(row.distance_limit),
        )
        for row in compared.itertuples()
    ]
    report = Report(
        metrics,
        include_tests=True,
        tags=[session.isoformat()],
        metadata={"version": str(version), "unusual": unusual_text(compared)},
    )
    snapshot = report.run(
        Dataset.from_pandas(current.loc[:, names], data_definition=definition),
        Dataset.from_pandas(reference.loc[:, names], data_definition=definition),
        timestamp=datetime.combine(session, time.min, tzinfo=UTC),
    )
    logger.info(
        "%s: %d features drawn, unusual: %s", session, len(compared), unusual_text(compared)
    )
    return snapshot


def project_of(workspace: RemoteWorkspace) -> Any:
    found = workspace.search_project(PROJECT)
    if found:
        return found[0]
    return workspace.create_project(PROJECT)


def runs_tagged(workspace: RemoteWorkspace, project_id: Any, tag: str) -> list[str]:
    # RemoteWorkspace.list_runs is not implemented; this listing returns tags without the report
    response = workspace._request(f"/api/projects/{project_id}/snapshots", "GET")
    rows = response.json()
    return [str(row["id"]) for row in rows if tag in row["tags"]]


def send(workspace: RemoteWorkspace, project_id: Any, session: date, snapshot: Any) -> bool:
    tag = session.isoformat()
    previous = runs_tagged(workspace, project_id, tag)
    added = workspace.add_run(project_id, snapshot, include_data=False)
    for run_id in previous:
        if run_id != str(added.id):
            workspace._request(f"/api/projects/{project_id}/{run_id}", "DELETE")
    return bool(previous)


def chosen(folder: Path, session: date | None) -> list[date]:
    if not folder.is_dir():
        raise ReportError(f"{folder} is missing")
    available = sessions_in(folder)
    if session is None:
        return available
    if session not in available:
        raise ReportError(f"{folder / session.isoformat()} is missing")
    return [session]


def draw_html(folder: Path, html: Path, session: date | None) -> None:
    days = chosen(folder, session)
    if not days:
        logger.info("nothing to draw")
        return
    if len(days) != 1:
        raise ReportError("html needs exactly one session")
    snapshot_of(folder, days[0]).save_html(str(html))


def draw_url(folder: Path, url: str, session: date | None) -> None:
    days = chosen(folder, session)
    if not days:
        logger.info("nothing to draw")
        return
    snapshots = [(day, snapshot_of(folder, day)) for day in days]
    try:
        workspace = RemoteWorkspace(url)
        project = project_of(workspace)
        for day, snapshot in snapshots:
            replaced = send(workspace, project.id, day, snapshot)
            extra = ", replaced the earlier report" if replaced else ""
            logger.info("%s sent to %s%s", day, url, extra)
    except (EvidentlyError, RequestException, OSError, ValueError) as error:
        raise ReportError(f"{url}: {error}") from error


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="drift_report")
    parser.add_argument("folder", type=Path)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--url")
    output.add_argument("--html", type=Path)
    parser.add_argument("--session", type=date.fromisoformat)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    args = parse(argv)
    try:
        if args.html is not None:
            draw_html(args.folder, args.html, args.session)
        else:
            draw_url(args.folder, args.url, args.session)
    except (ReportError, OSError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main(sys.argv[1:])
