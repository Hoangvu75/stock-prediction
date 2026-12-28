"""The model card: a text a person wrote, filled with the facts of a version's run.

MLflow shows it as Markdown on the page of the version.
"""

from io import StringIO
from pathlib import Path
from string import Template

import mlflow
import pandas as pd

from stock_prediction import registry

FOLDS = "folds.csv"
COMMIT = "mlflow.source.git.commit"
UNKNOWN = "unknown"
PARAMS = ("horizon", "train_start", "train_end", "model", "first_test", "last_test")
METRICS = {"rank_ic": ".3f", "mae": ".2%", "direction": ".1%"}
PLACEHOLDERS = (
    *PARAMS,
    *METRICS,
    "rows",
    "symbols",
    "features",
    "worst_period",
    "worst_rank_ic",
    "commit",
    "commit_full",
)


class CardError(Exception):
    """The model card cannot be read, or has a placeholder that nothing fills."""


def _template(text: str) -> Template:
    template = Template(text)
    if not template.is_valid():
        raise CardError("the model card has a $ without a placeholder name; write $$ for a $")
    if unknown := sorted(set(template.get_identifiers()) - set(PLACEHOLDERS)):
        names = ", ".join(f"${name}" for name in unknown)
        raise CardError(f"the model card has unknown placeholders: {names}")
    return template


def check(path: Path) -> str:
    """The text of the card, if it can be filled."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise CardError(f"cannot read the model card: {error}") from None
    _template(text)
    return text


def _learned(version: int) -> dict[str, str]:
    try:
        reference = registry.learned_from(version)
    except registry.NoReferenceError:
        return {}
    return {
        "rows": f"{len(reference):,}",
        "symbols": str(reference["symbol"].nunique()),
        "features": str(len(reference.columns.difference(["symbol", "date"]))),
    }


def _worst_fold(client: mlflow.MlflowClient, run_id: str) -> dict[str, str]:
    if FOLDS not in {artifact.path for artifact in client.list_artifacts(run_id)}:
        return {}
    text = mlflow.artifacts.load_text(f"runs:/{run_id}/{FOLDS}")
    folds = pd.read_csv(StringIO(text), dtype={"fold": str}).dropna(subset=["rank_ic"])
    if folds.empty:
        return {}
    worst = folds.sort_values("rank_ic").iloc[0]
    return {"worst_period": str(worst["fold"]), "worst_rank_ic": f"{worst['rank_ic']:.3f}"}


def fill(text: str, version: int) -> str:
    """The card with the facts of the version's run; a fact the run does not have is unknown."""
    template = _template(text)
    client, run_id = registry.run_of(version)
    run = client.get_run(run_id).data
    facts = {name: run.params[name] for name in PARAMS if name in run.params}
    facts |= {
        name: format(run.metrics[name], spec)
        for name, spec in METRICS.items()
        if name in run.metrics
    }
    if commit := run.tags.get(COMMIT):
        facts |= {"commit": commit[:7], "commit_full": commit}
    facts |= _learned(version) | _worst_fold(client, run_id)
    return template.substitute({name: facts.get(name, UNKNOWN) for name in PLACEHOLDERS})


def write(version: int, path: Path) -> str:
    """Fill the card at path and store it as the description of the version."""
    text = fill(check(path), version)
    mlflow.MlflowClient().update_model_version(registry.MODEL_NAME, str(version), description=text)
    return text
