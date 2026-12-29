# ruff: noqa: S101
import ast
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import definitions
import lab
import pandas as pd
import pytest
from feast import FeatureStore

HERE = Path(__file__).resolve().parent
SESSIONS = pd.date_range("2026-11-02", "2026-11-13", freq="B", unit="us")
SYMBOLS = ["AAA", "BBB"]


def made_up_features() -> Any:
    """Another number in every cell, so that a mix-up of rows or columns shows."""
    rows = pd.MultiIndex.from_product([SYMBOLS, SESSIONS], names=["symbol", "date"])
    features = rows.to_frame(index=False)
    for column, name in enumerate(definitions.FEATURES):
        features[name] = [row + column / 100 for row in range(len(features))]
    return features


def write_ours(folder: Path, features: Any, asked: Any) -> None:
    ours = folder.parent / "data" / "features"
    ours.mkdir(parents=True, exist_ok=True)
    features.to_parquet(ours / "features.parquet", index=False)
    asked.to_parquet(ours / "target.parquet", index=False)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the project with small made-up data, after `prepare` and `feast apply`."""
    folder = tmp_path / "feature_store"
    folder.mkdir()
    # Not the folder of the project: the lab has to find its files from anywhere
    monkeypatch.chdir(tmp_path)
    shutil.copy(HERE / "feature_store.yaml", folder)
    features = made_up_features()
    write_ours(folder, features, features[["symbol", "date"]])
    lab.main(["prepare"], folder)
    FeatureStore(str(folder)).apply(
        [
            definitions.symbol,
            definitions.prices,
            definitions.reports,
            definitions.reports_wrong,
            definitions.model_v8,
            definitions.model_next,
        ]
    )
    return folder


def test_compare_finds_no_difference(folder: Path) -> None:
    training = lab.compare_training(lab.open_store(folder), folder)

    assert training.asked == training.both == len(SYMBOLS) * len(SESSIONS)
    assert training.largest == 0
    assert training.only_feast == training.only_ours == 0


def test_compare_reports_a_changed_number(folder: Path) -> None:
    features = made_up_features()
    features.loc[3, "rsi_14"] += 0.5
    write_ours(folder, features, features[["symbol", "date"]])

    training = lab.compare_training(lab.open_store(folder), folder)

    assert training.both == len(features)
    assert training.largest == pytest.approx(0.5)


def test_features_older_than_the_ttl_stay_empty(folder: Path) -> None:
    newest = SESSIONS[-1]
    # In the evening, 14 days later, the features of 15:00 are 14 days and 4 hours old
    asked = pd.DataFrame(
        {
            "symbol": "AAA",
            "date": [newest, newest + pd.Timedelta(days=13), newest + pd.Timedelta(days=14)],
        }
    )
    write_ours(folder, made_up_features(), asked)

    training = lab.compare_training(lab.open_store(folder), folder)

    assert training.asked == 3
    assert training.both == 1
    assert training.only_feast == 1  # 13 days later
    assert training.only_ours == 0


def test_online_store_has_the_newest_session(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lab.main(["compare"], folder)
    assert "run `feast materialize` first" in capsys.readouterr().out

    store = lab.open_store(folder)
    store.materialize(
        datetime(2026, 11, 1, tzinfo=lab.VIETNAM), datetime(2026, 11, 14, tzinfo=lab.VIETNAM)
    )

    online = lab.compare_online(store, folder)
    assert online.session == "2026-11-13"
    assert online.symbols == online.found == online.identical == len(SYMBOLS)

    lab.main(["online", "AAA"], folder)
    assert "known at 2026-11-13 15:00, status OUTSIDE_MAX_AGE" in capsys.readouterr().out


def test_reports_show_only_what_was_published(folder: Path) -> None:
    values = {
        evening: (right, wrong)
        for evening, right, wrong in lab.report_values(lab.open_store(folder))
    }

    assert list(values) == lab.REPORT_EVENINGS
    assert values["2026-10-27"] == (0.05, -0.30)
    assert values["2026-10-28"] == (-0.30, -0.30)


def test_model_next_does_not_use_the_day_of_the_week(folder: Path) -> None:
    store = lab.open_store(folder)

    v8 = lab.names_in(store.get_feature_service("model_v8"))
    following = lab.names_in(store.get_feature_service("model_next"))

    assert len(v8) == 18
    assert len(following) == 17
    assert following == [name for name in v8 if name != "day_of_week"]


def test_the_project_computes_every_feature_of_prices() -> None:
    # Read, not imported: the project needs another version of pandas
    source = HERE.parent / "src" / "stock_prediction" / "features.py"
    lists = {
        node.target.id: ast.literal_eval(node.value)
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in ("FEATURES", "RETIRED")
        and node.value is not None
    }

    computed = {*lists["FEATURES"], *lists["RETIRED"]}
    assert {field.name for field in definitions.prices.features} <= computed


def test_missing_features_file_says_what_to_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        lab.main(["prepare"], tmp_path / "feature_store")

    assert stopped.value.code == 1
    assert "uv run dvc checkout" in capsys.readouterr().err
