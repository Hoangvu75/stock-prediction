"""Records evaluations in MLflow, so that every score can be traced to its code and data.

MLflow reads MLFLOW_TRACKING_URI; without it, runs go to mlflow.db in the working directory.
"""

import hashlib
import os
from collections.abc import Callable, Mapping
from pathlib import Path

import mlflow
import pandas as pd

from stock_prediction.evaluation import score
from stock_prediction.models import Model
from stock_prediction.target import HORIZON

EXPERIMENT = "evaluation"


def image_commit() -> str | None:
    """The commit this image was built from, or None outside an image."""
    # Set in the image, which CI builds from a clean checkout and which has no Git
    return os.environ.get("STOCK_PREDICTION_COMMIT") or None


def _code_tags() -> dict[str, str]:
    if commit := image_commit():
        return {"git_dirty": "false", "mlflow.source.git.commit": commit}
    import git

    # MLflow records the commit by itself, but not that the code differs from it
    repo = git.Repo(__file__, search_parent_directories=True)
    return {"git_dirty": str(repo.is_dirty(untracked_files=True)).lower()}


def version_tags(files: list[Path]) -> dict[str, str]:
    """Which code runs, whether it has uncommitted changes, and a hash of each data file."""
    tags = _code_tags()
    for file in files:
        # MLflow's own dataset digest covers only a sample of the rows. DVC identifies a file
        # by its MD5 too.
        digest = hashlib.md5(file.read_bytes(), usedforsecurity=False).hexdigest()
        tags[f"{file.stem}_md5"] = digest
    return tags


def log_scores(name: str, params: Mapping[str, float], predictions: pd.DataFrame) -> None:
    """Log one model's parameters, scores and rank IC per fold to the active run."""
    mlflow.log_params(
        {
            "model": name,
            **params,
            "horizon": HORIZON,
            # From the rows themselves: a constant would hide that other sessions were used
            "first_test": predictions["date"].min().date(),
            "last_test": predictions["date"].max().date(),
        }
    )
    # A model that never predicts a direction has no such metric
    scores = score(predictions, ["model"]).set_index("model").loc[name].dropna().to_dict()
    mlflow.log_metrics({str(metric): float(value) for metric, value in scores.items()})
    folds = score(predictions, ["fold"])
    for step, rank_ic in enumerate(folds["rank_ic"]):
        if pd.notna(rank_ic):
            mlflow.log_metric("fold_rank_ic", rank_ic, step=step)
    mlflow.log_text(folds.to_csv(index=False), "folds.csv")


def log_evaluation(
    predictions: pd.DataFrame, models: Mapping[str, Callable[[], Model]], files: list[Path]
) -> None:
    """One MLflow run per model: its parameters, scores and versions."""
    mlflow.set_experiment(EXPERIMENT)
    tags = version_tags(files)
    for name, make_model in models.items():
        with mlflow.start_run(run_name=name, tags=tags):
            log_scores(name, make_model().params, predictions[predictions["model"] == name])
