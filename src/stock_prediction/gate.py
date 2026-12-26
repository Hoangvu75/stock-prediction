"""The checks a registered model version must pass before it may become the champion.

The version's score belongs to its recipe, scored by walk-forward. The registered model itself has
learned from every row, so the gate also checks that model: its columns, what it has learned, and
whether its predictions are possible at all.
"""

import math
from dataclasses import dataclass

import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd
from mlflow.entities import RunData
from mlflow.pyfunc import PyFuncModel

from stock_prediction.evaluation import score, walk_forward
from stock_prediction.features import FEATURES
from stock_prediction.models import HistoricalMean, ZeroReturn
from stock_prediction.registry import CHAMPION, GATE_PASSED, GATE_TAG, MODEL_NAME
from stock_prediction.target import HORIZON

# Another random seed moves the score by about this much
MAX_SCORE_DROP = 0.005
# Five sessions in a row at the daily limit of HOSE
MAX_RETURN = 1.07**HORIZON - 1


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _run_data(client: mlflow.MlflowClient, version: str) -> RunData:
    run_id = client.get_model_version(MODEL_NAME, version).run_id
    return RunData() if run_id is None else client.get_run(run_id).data


def _predict(model: PyFuncModel, rows: pd.DataFrame) -> npt.NDArray[np.float64]:
    return np.asarray(model.predict(rows[list(FEATURES)]), dtype="float64")


def _rank_ic(model: PyFuncModel, rows: pd.DataFrame) -> float:
    if rows.empty:
        return math.nan
    predictions = rows[["date", "target"]].assign(model="", prediction=_predict(model, rows))
    return float(score(predictions, ["model"])["rank_ic"].iloc[0])


def _against_champion(champion: str, run: RunData, other: RunData) -> list[Check]:
    rank_ic, other_ic = (data.metrics.get("rank_ic", math.nan) for data in (run, other))
    period, other_period = (
        (data.params.get("first_test"), data.params.get("last_test")) for data in (run, other)
    )
    if None in period or period != other_period:
        keeps_up = Check(
            "keeps up with champion",
            False,
            f"tested {period[0]} to {period[1]}, version {champion} {other_period[0]} to "
            f"{other_period[1]}: the scores are not comparable",
        )
    else:
        keeps_up = Check(
            "keeps up with champion",
            rank_ic >= other_ic - MAX_SCORE_DROP,
            f"rank_ic {rank_ic:.4f}, version {champion} has {other_ic:.4f}",
        )
    end, other_end = run.params.get("train_end"), other.params.get("train_end")
    as_new = Check(
        "as new as champion",
        # ISO dates, which sort as text
        end is not None and other_end is not None and end >= other_end,
        f"learned until {end}, version {champion} until {other_end}",
    )
    return [keeps_up, as_new]


def _columns_detail(columns: list[str]) -> str:
    if columns == list(FEATURES):
        return f"the {len(FEATURES)} features in order"
    missing = [name for name in FEATURES if name not in columns]
    unexpected = [name for name in columns if name not in FEATURES]
    if not missing and not unexpected:
        return "the features in another order"
    return f"missing: {', '.join(missing) or 'none'}; unexpected: {', '.join(unexpected) or 'none'}"


def run_gate(version: int, features: pd.DataFrame, data: pd.DataFrame) -> list[Check]:
    """Check a version and tag it with the verdict.

    `features` has every session including the newest, `data` is the training data.
    """
    client = mlflow.MlflowClient()
    run = _run_data(client, str(version))
    rank_ic = run.metrics.get("rank_ic", math.nan)

    baselines = walk_forward(data, {"zero": ZeroReturn, "historical_mean": HistoricalMean})
    baseline = score(baselines, ["model"])["rank_ic"].max()
    checks = [
        Check(
            "beats baseline", rank_ic > baseline, f"rank_ic {rank_ic:.4f}, baseline {baseline:.4f}"
        )
    ]

    champion = client.get_registered_model(MODEL_NAME).aliases.get(CHAMPION)
    if champion is None:
        checks += [
            Check("keeps up with champion", True, "no champion yet"),
            Check("as new as champion", True, "no champion yet"),
        ]
    else:
        checks += _against_champion(champion, run, _run_data(client, champion))

    commit, dirty = run.tags.get("mlflow.source.git.commit"), run.tags.get("git_dirty")
    checks.append(
        Check(
            "traceable",
            dirty == "false" and bool(commit),
            f"commit {commit[:7] if commit else 'missing'}, git_dirty {dirty or 'missing'}",
        )
    )

    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
    signature = model.metadata.signature
    columns = [] if signature is None else [str(name) for name in signature.inputs.input_names()]
    right_columns = columns == list(FEATURES)
    checks.append(Check("right columns", right_columns, _columns_detail(columns)))

    if not right_columns:
        checks += [
            Check(name, False, "not run: wrong columns")
            for name in ("remembers", "possible predictions")
        ]
    else:
        first, last = run.params.get("first_test"), run.params.get("last_test")
        learned = data.iloc[:0]
        if first is not None and last is not None:
            learned = data[data["date"].between(pd.Timestamp(first), pd.Timestamp(last))]
        learned_ic = _rank_ic(model, learned)
        checks.append(
            Check(
                "remembers",
                learned_ic >= rank_ic,
                f"rank_ic {learned_ic:.4f} on sessions it has learned, needs {rank_ic:.4f}",
            )
        )

        predictions = _predict(model, features)
        checks.append(
            Check(
                "possible predictions",
                # NaN compares false, so it fails too
                bool(np.abs(predictions).max() <= MAX_RETURN),
                f"from {predictions.min():+.1%} to {predictions.max():+.1%}, "
                f"limit is {MAX_RETURN:.1%}",
            )
        )

    failed = [check.name for check in checks if not check.passed]
    if failed:
        client.set_model_version_tag(MODEL_NAME, str(version), "gate_failed", ",".join(failed))
    else:
        # From an earlier verdict; there may be none, which is fine
        client.delete_model_version_tag(MODEL_NAME, str(version), "gate_failed")
    client.set_model_version_tag(
        MODEL_NAME, str(version), GATE_TAG, "failed" if failed else GATE_PASSED
    )
    return checks
