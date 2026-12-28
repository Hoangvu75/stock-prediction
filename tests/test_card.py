from pathlib import Path

import mlflow
import pandas as pd
import pytest

from stock_prediction import card, registry
from tests.conftest import CARD

PARAMS = {
    "horizon": 5,
    "train_start": "2018-01-02",
    "train_end": "2025-12-31",
    "model": "lightgbm",
    "first_test": "2022-01-04",
    "last_test": "2025-12-24",
}
METRICS = {"rank_ic": 0.0456, "mae": 0.04567, "direction": 0.51234}
COMMIT = "0123456789abcdef"
FOLDS = """\
fold,mae,direction,rank_ic
2022H1,0.04,0.5,0.03
2022H2,0.05,0.49,
2023H1,0.04,0.52,-0.0312
2023H2,0.04,0.5,0.01
"""
TEXT = (
    "$horizon $train_start $train_end $model $first_test $last_test"
    " | $rank_ic $mae $direction | $rows $symbols $features"
    " | $worst_period $worst_rank_ic | $commit $commit_full\n"
)


@pytest.fixture(autouse=True)
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def register(*, folds: str = FOLDS, reference: bool = True) -> int:
    """A version whose run has the facts above, and 1,234 rows of 2 stocks with 3 features."""
    mlflow.set_experiment(registry.EXPERIMENT)
    with mlflow.start_run(tags={card.COMMIT: COMMIT}) as run:
        mlflow.log_params(PARAMS)
        mlflow.log_metrics(METRICS)
        mlflow.log_text(folds, card.FOLDS)
        if reference:
            index = pd.MultiIndex.from_product(
                [["AAA", "BBB"], pd.bdate_range("2018-01-02", periods=617)],
                names=["symbol", "date"],
            )
            frame = pd.DataFrame(0.0, index=index, columns=["ret_5", "rsi_14", "volume_z"])
            frame.reset_index().to_parquet(registry.REFERENCE)
            mlflow.log_artifact(registry.REFERENCE)
    client = mlflow.MlflowClient()
    if not client.search_registered_models():
        client.create_registered_model(registry.MODEL_NAME)
    created = client.create_model_version(
        registry.MODEL_NAME, source=run.info.artifact_uri, run_id=run.info.run_id
    )
    return int(created.version)


def test_every_placeholder_gets_the_fact_of_the_run() -> None:
    version = register()

    assert card.fill(TEXT, version) == (
        "5 2018-01-02 2025-12-31 lightgbm 2022-01-04 2025-12-24"
        " | 0.046 4.57% 51.2% | 1,234 2 3"
        " | 2023H1 -0.031 | 0123456 0123456789abcdef\n"
    )


@pytest.mark.parametrize(
    ("folds", "worst"),
    [
        ("fold,mae,direction,rank_ic\n2022H1,0.09,0.4,\n2022H2,0.04,0.5,0.02\n", "2022H2 0.020"),
        ("fold,mae,direction,rank_ic\n2022H1,0.09,0.4,\n", "unknown unknown"),
    ],
)
def test_a_fold_without_a_rank_ic_is_never_the_worst(folds: str, worst: str) -> None:
    version = register(folds=folds)

    assert card.fill("$worst_period $worst_rank_ic", version) == worst


def test_a_version_without_its_reference_says_unknown() -> None:
    version = register(reference=False)

    assert card.fill("$rows rows of $symbols, $features features, $model", version) == (
        "unknown rows of unknown, unknown features, lightgbm"
    )


def test_an_unknown_placeholder_is_named(tmp_path: Path) -> None:
    version = register()
    path = tmp_path / "card.md"
    path.write_text("over $horizon sessions, $nope and ${other}\n", encoding="utf-8")

    named = r"unknown placeholders: \$nope, \$other"
    with pytest.raises(card.CardError, match=named):
        card.check(path)
    with pytest.raises(card.CardError, match=named):
        card.fill(path.read_text(encoding="utf-8"), version)


def test_a_dollar_without_a_name_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "card.md"
    path.write_text("costs $5\n", encoding="utf-8")

    with pytest.raises(card.CardError, match=r"write \$\$ for a \$"):
        card.check(path)


def test_a_missing_card_cannot_be_read(tmp_path: Path) -> None:
    with pytest.raises(card.CardError, match="cannot read the model card"):
        card.check(tmp_path / "missing.md")


def test_the_real_card_has_only_known_placeholders() -> None:
    text = card.check(CARD)

    assert "$horizon" in text


def test_write_stores_the_card_as_the_description() -> None:
    version = register()

    text = card.write(version, CARD)

    description = (
        mlflow.MlflowClient().get_model_version(registry.MODEL_NAME, str(version)).description
    )
    assert description == text
    assert "| Learned from | 1,234 rows of 2 stocks, 2018-01-02 to 2025-12-31 |" in text
    assert "[0123456](https://github.com/Hoangvu75/stock-prediction/tree/0123456789abcdef)" in text
    assert "$" not in text
