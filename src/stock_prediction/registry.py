"""The model registry: numbered model versions, and an alias for the version in use."""

from collections.abc import Callable
from importlib.metadata import version as installed_version
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import ModelSignature, infer_signature

from stock_prediction.evaluation import walk_forward
from stock_prediction.features import FEATURES
from stock_prediction.models import LightGbmModel, LinearModel, Model
from stock_prediction.tracking import log_scores, version_tags

EXPERIMENT = "training"
MODEL_NAME = "vn30-return-5d"
CHAMPION = "champion"
GATE_TAG = "gate"
GATE_PASSED = "passed"


class UncommittedCodeError(Exception):
    """The running code differs from its commit, so the model could not be rebuilt from Git."""


class GateNotPassedError(Exception):
    """The version has not passed the gate, so it may not become the champion."""


def _requirements(*packages: str) -> list[str]:
    # Listed by hand: MLflow's own detection takes 10 seconds and also picks up pytest
    return [
        f"{package}=={installed_version(package)}"
        for package in ("mlflow", "numpy", "pandas", *packages)
    ]


def _register(model: Model, signature: ModelSignature) -> int:
    """Log a fitted model in its own MLflow flavour, as a new version of the registered model."""
    if isinstance(model, LightGbmModel):
        # The Booster, not the scikit-learn wrapper: MLflow stores it in LightGBM's own text
        # format instead of a pickle
        info = mlflow.lightgbm.log_model(
            model.regressor.booster_,
            name="model",
            signature=signature,
            pip_requirements=_requirements("lightgbm"),
            registered_model_name=MODEL_NAME,
        )
    elif isinstance(model, LinearModel):
        info = mlflow.sklearn.log_model(
            model.pipeline,
            name="model",
            signature=signature,
            pip_requirements=_requirements("scikit-learn", "skops"),
            registered_model_name=MODEL_NAME,
        )
    else:
        raise TypeError(f"{type(model).__name__} has no MLflow flavour")
    return int(info.registered_model_version)


def train_and_register(
    data: pd.DataFrame, files: list[Path], name: str, make_model: Callable[[], Model]
) -> int:
    """Score this way of training on the test period, then fit on every row and register that model.

    The score belongs to the recipe, not to the registered model: that one has also learned from the
    test period and the holdout, so no session is left that could score it fairly.
    """
    tags = version_tags(files)
    if tags["git_dirty"] == "true":
        raise UncommittedCodeError(
            "the code has uncommitted changes, so this model could not be rebuilt from Git; "
            "commit them first"
        )
    predictions = walk_forward(data, {name: make_model})
    model = make_model()
    model.fit(data, data["target"])

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name, tags=tags):
        log_scores(name, model.params, predictions)
        mlflow.log_params(
            {"train_start": data["date"].min().date(), "train_end": data["date"].max().date()}
        )
        # With a signature the model rejects input with missing columns or wrong types
        example = data.head()
        return _register(model, infer_signature(example[list(FEATURES)], model.predict(example)))


def promote(version: int, *, skip_gate: bool = False) -> int | None:
    """Make a version the champion and return the previous one, if there was one."""
    client = mlflow.MlflowClient()
    if not skip_gate:
        verdict = client.get_model_version(MODEL_NAME, str(version)).tags.get(GATE_TAG)
        if verdict != GATE_PASSED:
            raise GateNotPassedError(
                f"version {version} has not passed the gate (verdict: {verdict or 'not checked'}); "
                f"see `stock-prediction gate --version {version}`. Use --skip-gate only for a "
                "rollback"
            )
    previous = client.get_registered_model(MODEL_NAME).aliases.get(CHAMPION)
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))
    return None if previous is None else int(previous)


def predict_with_champion(features: pd.DataFrame) -> pd.DataFrame:
    """Predictions of the champion, each with the version that made it."""
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version
    # By number, not by alias: the alias could move between the two calls
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
    return features[["date", "symbol"]].assign(
        prediction=model.predict(features[list(FEATURES)]), model_version=int(version)
    )
