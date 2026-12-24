"""Hyperparameter search on the tuning period, so that the test period stays unseen until models
are compared on it.
"""

import logging
from collections.abc import Callable

import mlflow
import optuna
import pandas as pd
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from stock_prediction.evaluation import (
    FIRST_TEST,
    FIRST_TUNING,
    Fold,
    predict_fold,
    score,
    walk_forward_folds,
)
from stock_prediction.models import LightGbmModel, LinearModel, Model

EXPERIMENT = "tuning"

logger = logging.getLogger(__name__)

SPACES: dict[str, Callable[[optuna.Trial], Model]] = {
    "ridge": lambda trial: LinearModel(alpha=trial.suggest_float("alpha", 1e-1, 1e9, log=True)),
    "lightgbm": lambda trial: LightGbmModel(
        n_estimators=trial.suggest_int("n_estimators", 50, 400, log=True),
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        num_leaves=trial.suggest_int("num_leaves", 4, 64, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 50, 2000, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 1e3, log=True),
    ),
}


def _trial_rank_ic(trial: optuna.Trial, data: pd.DataFrame, folds: list[Fold], name: str) -> float:
    """Rank IC of one trial over all tuning folds, logged to a nested MLflow run."""

    def make_model() -> Model:
        # Optuna returns the same value when a trial suggests a parameter again
        return SPACES[name](trial)

    with mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True):
        mlflow.log_params(dict(make_model().params))
        predictions = []
        state = "complete"
        for step, fold in enumerate(folds):
            predictions.append(predict_fold(data, fold, name, make_model))
            rank_ic: float = score(pd.concat(predictions), ["model"])["rank_ic"].item()
            mlflow.log_metric("rank_ic", rank_ic, step=step)
            trial.report(rank_ic, step)
            if trial.should_prune():
                state = "pruned"
                break
        mlflow.set_tag("state", state)
    # Raised once the run has ended, so that MLflow does not mark it as failed
    if state == "pruned":
        raise optuna.TrialPruned
    return rank_ic


def tune(data: pd.DataFrame, name: str, trials: int, tags: dict[str, str]) -> dict[str, float]:
    """The parameters with the best mean daily rank IC on the tuning folds."""
    folds = walk_forward_folds(pd.DatetimeIndex(data["date"].unique()), FIRST_TUNING, FIRST_TEST)
    # One line per trial would bury the summary below
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=0),
        pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=2),
    )
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name, tags=tags):
        mlflow.log_params(
            {
                "model": name,
                "trials": trials,
                # From the folds themselves: a constant would hide that others were used
                "first_tuning": folds[0].test.min().date(),
                "last_tuning": folds[-1].test.max().date(),
            }
        )
        study.optimize(lambda trial: _trial_rank_ic(trial, data, folds, name), n_trials=trials)
        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_rank_ic", study.best_value)
    pruned = len(study.get_trials(states=(TrialState.PRUNED,)))
    logger.info(
        "%d trials, %d pruned, best rank_ic %.4f with %s",
        len(study.trials),
        pruned,
        study.best_value,
        study.best_params,
    )
    return study.best_params
