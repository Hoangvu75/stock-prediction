import json
import logging
import os
from collections.abc import Callable, Iterator
from datetime import date, datetime, tzinfo
from pathlib import Path

import httpx
import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from stock_prediction import cli, registry
from stock_prediction.backtest import backtest
from stock_prediction.data import dnse_auth
from stock_prediction.data.dnse_auth import MissingCredentialsError
from stock_prediction.data.sources import PriceSource
from stock_prediction.evaluation import HOLDOUT_START
from stock_prediction.features import FEATURES
from stock_prediction.proposal import ProposalError
from tests.conftest import CARD, Rewrite, pass_gate, register_lightgbm, served

UNIVERSE = """\
index: TEST
size: 2
base:
  effective_from: 2026-01-01
  symbols: [AAA, BBB]
changes:
  - effective_from: 2026-03-02
    add: [CCC]
    remove: [BBB]
"""


def prices(symbol: str, closes: list[float]) -> pd.DataFrame:
    days = pd.date_range("2026-01-05", periods=len(closes))
    ohlc = {column: closes for column in ("open", "high", "low", "close")}
    return pd.DataFrame({"symbol": symbol, "date": days, **ohlc, "volume": 100})


requested_ends: list[date] = []


class FakeSource:
    name = "fake"

    def __init__(self, client: httpx.Client) -> None: ...

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        requested_ends.append(end)
        return prices(symbol, [10.0, 11.0]).drop(columns="symbol")


class LateSource(FakeSource):
    """BBB's last session is not published yet."""

    def fetch(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        frame = super().fetch(symbol, start, end)
        return frame.iloc[:-1] if symbol == "BBB" else frame


def run_ingest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    source: Callable[[httpx.Client], PriceSource] = FakeSource,
) -> None:
    universe = tmp_path / "universe.yaml"
    universe.write_text(UNIVERSE, encoding="utf-8")
    requested_ends.clear()
    monkeypatch.setitem(cli.SOURCES, "dnse", source)
    argv = ["prog", "ingest", "--universe", str(universe), "--raw-dir", str(tmp_path), *extra]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()


def test_ingest_writes_every_symbol_ever_in_the_universe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_ingest(tmp_path, monkeypatch, "--end", "2026-01-31")

    written = pd.read_parquet(tmp_path / "prices_dnse.parquet")
    assert sorted(written["symbol"].unique()) == ["AAA", "BBB", "CCC"]


def test_ingest_defaults_end_to_latest_complete_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "latest_complete_day", lambda now: date(2026, 2, 3))

    run_ingest(tmp_path, monkeypatch)

    assert set(requested_ends) == {date(2026, 2, 3)}


def test_ingest_session_writes_when_every_symbol_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_ingest(tmp_path, monkeypatch, "--session", "2026-01-06")

    assert set(requested_ends) == {date(2026, 1, 6)}
    assert len(pd.read_parquet(tmp_path / "prices_dnse.parquet")) == 6


def test_ingest_session_missing_for_a_symbol_exits_and_keeps_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    output = tmp_path / "prices_dnse.parquet"
    output.write_bytes(b"previous version")

    with pytest.raises(SystemExit) as exit_info:
        run_ingest(tmp_path, monkeypatch, "--session", "2026-01-06", source=LateSource)

    assert exit_info.value.code == 1
    assert "no prices for 2026-01-06 yet: BBB" in caplog.text
    assert output.read_bytes() == b"previous version"


def test_ingest_refuses_session_with_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_ingest(tmp_path, monkeypatch, "--session", "2026-01-06", "--end", "2026-01-06")

    assert exit_info.value.code == 2
    assert not requested_ends


def run_trading_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, now: str, sessions: list[str], *argv: str
) -> None:
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            return datetime.fromisoformat(now).astimezone(tz)

    monkeypatch.setattr(cli, "datetime", FixedTime)
    monkeypatch.setattr(dnse_auth, "CREDENTIALS_FILE", tmp_path / "dnse.env")
    monkeypatch.setenv("DNSE_API_KEY", "test-key")
    monkeypatch.setenv("DNSE_API_SECRET", "test-secret")
    monkeypatch.setattr(
        cli, "dnse_sessions", lambda client, auth: [date.fromisoformat(s) for s in sessions]
    )
    monkeypatch.setattr("sys.argv", ["prog", "trading-day", *argv])
    cli.main()


FRIDAY = "2026-12-25T10:00:00+07:00"


@pytest.mark.parametrize(
    ("now", "sessions", "argv", "expected"),
    [
        (FRIDAY, ["2026-12-25", "2026-12-28", "2026-12-30"], [], "true"),
        (FRIDAY, ["2026-12-25", "2026-12-28", "2026-12-30"], ["--date", "2026-12-29"], "false"),
        # a Saturday: the list starts at Monday
        ("2026-12-26T10:00:00+07:00", ["2026-12-28", "2026-12-29"], [], "false"),
        # still Sunday in UTC, already Monday in Vietnam
        ("2026-12-27T18:00:00+00:00", ["2026-12-28", "2026-12-29"], [], "true"),
    ],
)
def test_trading_day_prints_only_the_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    now: str,
    sessions: list[str],
    argv: list[str],
    expected: str,
) -> None:
    run_trading_day(tmp_path, monkeypatch, now, sessions, *argv)

    assert capsys.readouterr().out == f"{expected}\n"


@pytest.mark.parametrize(
    ("sessions", "day", "error"),
    [
        (["2026-12-25", "2026-12-28"], "2026-12-24", "not 2026-12-24"),
        (["2026-12-25", "2026-12-28"], "2026-12-29", "not 2026-12-29"),
        ([], "2026-12-25", "no sessions"),
    ],
)
def test_trading_day_outside_what_dnse_knows_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    sessions: list[str],
    day: str,
    error: str,
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run_trading_day(tmp_path, monkeypatch, FRIDAY, sessions, "--date", day)

    assert exit_info.value.code == 1
    assert error in caplog.text
    assert capsys.readouterr().out == ""


HOLIDAY = ["2027-02-02", "2027-02-03", "2027-02-11"]


@pytest.mark.parametrize(
    ("now", "day", "expected", "following"),
    [
        ("2027-02-03T10:00:00+07:00", "2027-02-03", "true", "2027-02-11"),
        ("2027-02-03T10:00:00+07:00", "2027-02-04", "false", "2027-02-11"),
        ("2027-02-03T10:00:00+07:00", None, "true", "2027-02-11"),
        (FRIDAY, "2026-12-25", "true", "2026-12-28"),
        (FRIDAY, "2026-12-26", "false", "2026-12-28"),
    ],
)
def test_trading_day_writes_the_next_session_and_keeps_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    now: str,
    day: str | None,
    expected: str,
    following: str,
) -> None:
    sessions = HOLIDAY if now.startswith("2027") else ["2026-12-25", "2026-12-28", "2026-12-30"]
    path = tmp_path / "next"
    argv = ["--next-file", str(path)]
    if day is not None:
        argv = ["--date", day, *argv]

    run_trading_day(tmp_path, monkeypatch, now, sessions, *argv)

    assert capsys.readouterr().out == f"{expected}\n"
    assert path.read_text(encoding="utf-8") == following


def test_trading_day_without_a_later_session_still_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = tmp_path / "next"

    run_trading_day(
        tmp_path, monkeypatch, "2027-02-11T10:00:00+07:00", HOLIDAY, "--next-file", str(path)
    )

    assert "no session after 2027-02-11" in caplog.text
    assert capsys.readouterr().out == "true\n"
    assert path.read_text(encoding="utf-8") == ""


def test_ingest_without_a_key_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def no_key(client: httpx.Client) -> PriceSource:
        raise MissingCredentialsError("no key")

    monkeypatch.setattr("sys.argv", ["prog", "ingest", "--raw-dir", str(tmp_path)])
    monkeypatch.setitem(cli.SOURCES, "dnse", no_key)

    with pytest.raises(SystemExit, match="1"):
        cli.main()

    assert "no key" in caplog.text
    assert not list(tmp_path.iterdir())


def test_compare_prints_a_row_per_symbol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for source in ("dnse", "yahoo"):
        prices("AAA", [100.0, 101.0, 102.0]).to_parquet(tmp_path / f"prices_{source}.parquet")
    monkeypatch.setattr("sys.argv", ["prog", "compare", "--raw-dir", str(tmp_path)])

    cli.main()

    assert "AAA" in capsys.readouterr().out


def test_fetch_model_bad_uri_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["prog", "fetch-model", "mlflow://vn30-return-5d", str(tmp_path / "model")]
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert "mlflow://name/version" in caplog.text
    assert not (tmp_path / "model" / "registry.json").exists()


def test_unknown_source_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        run_ingest(tmp_path, monkeypatch, "--source", "nope")


def run_validate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: pd.DataFrame) -> Path:
    """300 rows by default, so one repaired row stays under the 0.5% limit."""
    (tmp_path / "universe.yaml").write_text(UNIVERSE, encoding="utf-8")
    (tmp_path / "listings.yaml").write_text("{}\n", encoding="utf-8")
    raw.to_parquet(tmp_path / "prices_dnse.parquet")
    output = tmp_path / "validated" / "prices.parquet"
    argv = ["prog", "validate", "--universe", str(tmp_path / "universe.yaml")]
    argv += ["--listings", str(tmp_path / "listings.yaml"), "--raw-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", [*argv, "--output", str(output)])
    cli.main()
    return output


def raw_prices() -> pd.DataFrame:
    return pd.concat([prices(s, [100.0] * 100) for s in ("AAA", "BBB", "CCC")], ignore_index=True)


def test_validate_writes_repaired_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw = raw_prices()
    raw.loc[0, "high"] = 99.0

    output = run_validate(tmp_path, monkeypatch, raw)

    assert pd.read_parquet(output).loc[0, "high"] == 100.0
    assert any(r.levelname == "WARNING" and "1 of 300" in r.getMessage() for r in caplog.records)


def test_validate_refuses_a_source_that_needs_many_repairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    raw = raw_prices()
    raw.loc[[0, 1], "high"] = 99.0

    with pytest.raises(SystemExit) as exit_info:
        run_validate(tmp_path, monkeypatch, raw)

    assert exit_info.value.code == 1
    assert "needed repair" in caplog.text
    assert not (tmp_path / "validated").exists()


def test_validate_bad_data_exits_and_keeps_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    output = tmp_path / "validated" / "prices.parquet"
    output.parent.mkdir()
    output.write_bytes(b"previous version")
    raw = raw_prices()

    with pytest.raises(SystemExit) as exit_info:
        run_validate(tmp_path, monkeypatch, raw[raw["symbol"] != "CCC"])

    assert exit_info.value.code == 1
    assert "all_symbols_present" in caplog.text
    assert output.read_bytes() == b"previous version"
    assert list(output.parent.iterdir()) == [output]


def test_features_writes_features_and_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    raw_prices().to_parquet(tmp_path / "prices.parquet")
    argv = ["prog", "features", "--prices", str(tmp_path / "prices.parquet")]
    monkeypatch.setattr("sys.argv", [*argv, "--output-dir", str(tmp_path / "features")])

    cli.main()

    # 100 sessions per symbol: features need 61 of them, the target 5 more after each
    assert len(pd.read_parquet(tmp_path / "features" / "features.parquet")) == 3 * 40
    assert len(pd.read_parquet(tmp_path / "features" / "target.parquet")) == 3 * 95
    assert "features: 120 rows, 2026-03-06 to 2026-04-14" in caplog.text
    assert "target: 285 rows" in caplog.text


def write_features_and_target(folder: Path, start: str = "2024-07-01", signal: float = 0.0) -> None:
    rng = np.random.default_rng(0)
    days = pd.bdate_range(start, "2026-03-31")
    index = pd.MultiIndex.from_product([["AAA", "BBB", "CCC"], days], names=["symbol", "date"])
    values = rng.normal(0, 1, (len(index), len(FEATURES)))
    features = pd.DataFrame(values, index=index, columns=list(FEATURES)).reset_index()
    noise = rng.normal(0, 0.03, len(features))
    target = features[["symbol", "date"]].assign(target=signal * features["ret_5"] + noise)
    features.to_parquet(folder / "features.parquet")
    # as from build_target: the last sessions have no target yet
    target[target["date"] < days[-5]].to_parquet(folder / "target.parquet")


@pytest.mark.usefixtures("params_file")
def test_evaluate_writes_predictions_of_every_model_before_the_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_features_and_target(tmp_path)
    monkeypatch.chdir(tmp_path)  # MLflow's default store is in the working directory
    argv = ["prog", "evaluate", "--features-dir", str(tmp_path)]
    monkeypatch.setattr("sys.argv", [*argv, "--output-dir", str(tmp_path / "evaluation")])

    cli.main()

    assert [path.name for path in (tmp_path / "evaluation").iterdir()] == ["predictions.parquet"]
    predictions = pd.read_parquet(tmp_path / "evaluation" / "predictions.parquet")
    models = ["zero", "historical_mean", "ridge", "lightgbm"]
    assert list(predictions["model"].unique()) == models
    assert set(predictions["fold"]) == {"2025H1", "2025H2"}
    assert predictions["date"].max() < HOLDOUT_START
    assert "score by model" in caplog.text
    assert "rank_ic per fold" in caplog.text
    assert (tmp_path / "mlflow.db").exists()
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    zero_mae = pytest.approx(predictions["target"].abs().mean(), abs=1e-6)
    assert metrics["zero"] == {"mae": zero_mae, "rank_ic": 0.0}
    assert set(metrics["ridge"]) == {"mae", "direction", "rank_ic"}
    assert set(metrics["lightgbm"]) == {"mae", "direction", "rank_ic"}


@pytest.mark.usefixtures("params_file")
def test_holdout_and_backtest_keep_the_periods_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_features_and_target(tmp_path)
    (tmp_path / "universe.yaml").write_text(UNIVERSE, encoding="utf-8")
    dates = pd.read_parquet(tmp_path / "features.parquet")[["symbol", "date"]]
    dates.assign(open=100.0).to_parquet(tmp_path / "prices.parquet")
    monkeypatch.chdir(tmp_path)
    traded = []

    def spy(predictions: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        traded.append((predictions, prices))
        return backtest(predictions, prices)

    monkeypatch.setattr(cli, "trade", spy)

    def run(*argv: str) -> None:
        monkeypatch.setattr("sys.argv", ["prog", *argv])
        cli.main()

    run("evaluate", "--features-dir", ".")
    run("holdout", "--features-dir", ".")
    trading = ("--prices", "prices.parquet", "--universe", "universe.yaml")
    run("backtest", *trading)
    run("backtest", *trading, "--predictions", "data/holdout/predictions.parquet")

    (before, prices_before), (after, prices_after) = traded
    assert max(before["date"].max(), prices_before["date"].max()) < HOLDOUT_START
    assert set(before["symbol"]) == {"AAA", "BBB", "CCC"}  # membership is not known yet
    assert after["date"].min() >= HOLDOUT_START
    assert prices_after["date"].max() == dates["date"].max()
    change = pd.Timestamp("2026-03-02")
    assert set(after.loc[after["date"] < change, "symbol"]) == {"AAA", "BBB"}
    assert set(after.loc[after["date"] >= change, "symbol"]) == {"AAA", "CCC"}
    assert (tmp_path / "data" / "holdout" / "metrics.json").exists()
    metrics = json.loads((tmp_path / "backtest.json").read_text(encoding="utf-8"))
    assert set(metrics) == {"zero", "historical_mean", "ridge", "lightgbm"}
    assert "after costs, by year" in caplog.text


def test_tune_rewrites_only_its_own_section(
    tmp_path: Path,
    params_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    # long enough for two tuning folds, 2021H1 and 2021H2
    write_features_and_target(tmp_path, start="2020-07-01")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("stock_prediction.tracking.version_tags", lambda files: {"git": "x"})
    before = params_file.read_text(encoding="utf-8").splitlines()
    argv = ["prog", "tune", "--model", "ridge", "--trials", "2", "--features-dir", "."]
    monkeypatch.setattr("sys.argv", argv)

    cli.main()

    after = params_file.read_text(encoding="utf-8").splitlines()
    # the comment, the ridge header, and the lightgbm section are kept as they were
    assert after[:2] == before[:2]
    assert after[3:] == before[3:]
    assert after[2] != before[2]
    alpha = yaml.safe_load("\n".join(after))["ridge"]["alpha"]
    assert 1e-1 <= alpha <= 1e9
    assert "2 trials, 0 pruned, best rank_ic" in caplog.text


@pytest.mark.parametrize("model", ["ridge", "lightgbm"])
@pytest.mark.usefixtures("params_file")
def test_train_gate_promote_predict_and_explain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    model: str,
) -> None:
    caplog.set_level(logging.INFO)
    write_features_and_target(tmp_path, signal=0.01)
    (tmp_path / "universe.yaml").write_text(UNIVERSE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    git_dirty = "true"
    monkeypatch.setattr(
        "stock_prediction.registry.version_tags",
        lambda files: {"git_dirty": git_dirty, "mlflow.source.git.commit": "0123456789"},
    )

    def run(*argv: str) -> None:
        monkeypatch.setattr("sys.argv", ["prog", *argv])
        cli.main()

    with pytest.raises(SystemExit, match="1"):
        run("train", "--features-dir", ".", "--card", str(CARD))
    assert "uncommitted changes" in caplog.text
    git_dirty = "false"
    card = ("--card", str(CARD))
    run("train", "--features-dir", ".", "--model", model, "--version-file", "version", *card)
    assert Path("version").read_text(encoding="utf-8") == "1"
    description = _description(1)
    assert description is not None
    assert "rows of 3 stocks" in description
    assert "[0123456](https://github.com/Hoangvu75/stock-prediction/tree/0123456789)" in description
    with pytest.raises(SystemExit, match="1"):
        run("promote", "--version", "1", "--unserved")
    assert "stock-prediction gate --version 1" in caplog.text
    run("gate", "--version", "1", "--features-dir", ".")
    run("promote", "--version", "1", "--unserved")
    predict = "predict --features-dir . --universe universe.yaml --output-dir out".split()
    with pytest.raises(SystemExit, match="1"):
        run(*predict, "--approved-version", "2")
    assert "the champion is version 1, but the approved version is 2" in caplog.text
    assert not Path("out").exists()
    run(*predict, "--approved-version", "1")

    assert "registered vn30-return-5d version 1" in caplog.text
    assert "PASS  traceable               commit 0123456, git_dirty false" in caplog.text
    assert "version 1 passed the gate" in caplog.text
    assert "champion: version none -> 1" in caplog.text
    # named after the last session, with only the members of the index on that day
    predictions = pd.read_parquet("out/2026-03-31.parquet")
    assert set(predictions["symbol"]) == {"AAA", "CCC"}
    assert predictions["prediction"].is_monotonic_decreasing
    assert (predictions["model_version"] == 1).all()

    # the prediction that was published, of the champion on the last session
    capsys.readouterr()
    explain = ("explain", "--features-dir", ".", "--universe", "universe.yaml")
    run(*explain, "--symbol", "ccc", "--top", "3")
    printed = capsys.readouterr().out
    ccc = float(predictions.loc[predictions["symbol"] == "CCC", "prediction"].iloc[0])
    rank = int((predictions["prediction"] > ccc).sum()) + 1
    assert printed.startswith(f"CCC on 2026-03-31, version 1: {ccc:+.2%}, rank {rank} of 2\n")
    assert "15 other features" in printed
    assert len(printed.splitlines()) == 9
    # BBB left the index on 2026-03-02
    run(*explain, "--symbol", "BBB", "--session", "2026-02-27", "--version", "1")
    assert capsys.readouterr().out.startswith("BBB on 2026-02-27, version 1: ")


@pytest.mark.usefixtures("params_file")
def test_a_version_that_fails_the_gate_is_promoted_only_when_skipping_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_features_and_target(tmp_path, signal=0.01)
    target = pd.read_parquet(tmp_path / "target.parquet")
    # in percent instead of a fraction: the same ranking, impossible returns
    target.assign(target=100 * target["target"]).to_parquet(tmp_path / "target.parquet")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "stock_prediction.registry.version_tags",
        lambda files: {"git_dirty": "false", "mlflow.source.git.commit": "0123456789"},
    )

    def run(*argv: str) -> None:
        monkeypatch.setattr("sys.argv", ["prog", *argv])
        cli.main()

    run("train", "--features-dir", ".", "--model", "ridge", "--card", str(CARD))
    for argv in (("gate", "--features-dir", "."), ("promote", "--unserved")):
        with pytest.raises(SystemExit) as exit_info:
            run(*argv, "--version", "1")
        assert exit_info.value.code == 1
    run("promote", "--version", "1", "--skip-gate", "--unserved")

    assert "FAIL  possible predictions" in caplog.text
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert errors[0] == "version 1 failed the gate: possible predictions"
    assert "verdict: failed" in errors[1]
    assert "skipped the gate for version 1" in caplog.text
    assert "champion: version none -> 1" in caplog.text


@pytest.mark.usefixtures("params_file")
def test_backfill_predicts_as_the_daily_pipeline_would_have(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    write_features_and_target(tmp_path, signal=0.01)
    features = pd.read_parquet(tmp_path / "features.parquet")
    prices = features[["symbol", "date"]].assign(close=1.0)
    prices.to_parquet(tmp_path / "prices.parquet")
    (tmp_path / "universe.yaml").write_text(UNIVERSE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "stock_prediction.registry.version_tags", lambda files: {"git_dirty": "false"}
    )
    now = ""

    class FixedTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            return datetime.fromisoformat(now).astimezone(tz)

    monkeypatch.setattr(cli, "datetime", FixedTime)
    monkeypatch.setattr("stock_prediction.registry.datetime", FixedTime)

    def run(command: str, *argv: str) -> None:
        monkeypatch.setattr("sys.argv", ["prog", command, *argv])
        cli.main()

    def predict(day: str) -> pd.DataFrame:
        """What the daily pipeline publishes, which knows nothing of the days that follow."""
        Path("then").mkdir(exist_ok=True)
        features[features["date"] <= day].to_parquet("then/features.parquet")
        run("predict", "--features-dir", "then", "--universe", "universe.yaml", "--output-dir", ".")
        return pd.read_parquet(f"{day}.parquet")

    # Version 2 takes over on Wednesday the 25th, after the prediction of that evening
    expected: dict[str, pd.DataFrame] = {}
    for version, model, moment, days in (
        ("1", "ridge", "2026-03-23T10:00:00+07:00", ("2026-03-23", "2026-03-24", "2026-03-25")),
        ("2", "lightgbm", "2026-03-25T19:30:00+07:00", ("2026-03-26", "2026-03-30")),
    ):
        now = moment
        run("train", "--features-dir", ".", "--model", model, "--card", str(CARD))
        run("promote", "--version", version, "--skip-gate", "--unserved")
        expected |= {day: predict(day) for day in days}

    now = "2026-03-31T21:00:00+07:00"
    backfill = ("--features-dir", ".", "--prices", "prices.parquet", "--universe", "universe.yaml")
    published = Path("published.txt")
    published.write_text("2026-03-20/predictions.parquet\n2026-03-27/predictions.parquet\n")
    run("backfill", *backfill, "--published", "published.txt", "--output-dir", "out")

    # neither the published ones, nor any before them, nor today
    assert sorted(path.name for path in Path("out").iterdir()) == sorted(expected)
    for day, predictions in expected.items():
        pd.testing.assert_frame_equal(
            pd.read_parquet(f"out/{day}/predictions.parquet"), predictions
        )
        for name in ("prices", "features"):
            assert pd.read_parquet(f"out/{day}/{name}.parquet")["date"].max() == pd.Timestamp(day)
    assert "5 sessions to predict: 2026-03-23, 2026-03-24" in caplog.text
    assert "2026-03-25: 2 symbols, version 1" in caplog.text
    assert "2026-03-26: 2 symbols, version 2" in caplog.text
    assert "no prediction for" not in caplog.text

    # a member without a price on that day
    gone = (features["symbol"] == "CCC") & (features["date"] == "2026-03-26")
    features[~gone].to_parquet("features.parquet")
    run("backfill", *backfill, "--published", "published.txt", "--output-dir", "out")
    assert "2026-03-26: no prediction for CCC" in caplog.text

    # nothing is published yet, so nothing is missing
    published.write_text("")
    run("backfill", *backfill, "--published", "published.txt", "--output-dir", "empty")
    assert list(Path("empty").iterdir()) == []

    # before there was a champion
    published.write_text("2026-03-18/predictions.parquet\n")
    with pytest.raises(SystemExit, match="1"):
        run("backfill", *backfill, "--published", "published.txt", "--output-dir", "early")
    assert "no version was the champion at 2026-03-19 19:00" in caplog.text


@pytest.mark.parametrize(
    "argv",
    [
        ["prog", "api"],
        ["prog", "api", "--model-url", "http://model"],
        ["prog", "api", "--model-name", "vn30-return-5d"],
    ],
)
def test_api_requires_model_url_and_name(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr("sys.argv", argv)

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 2


class _Served:
    state = type("State", (), {"metrics": None})()


class _Pool:
    def close(self) -> None:
        return None


@pytest.mark.parametrize(
    "argv",
    [
        ["serve", "--name", "vn30-return-5d"],
        ["api", "--model-url", "http://model", "--model-name", "vn30-return-5d"],
    ],
)
def test_both_servers_keep_an_idle_connection_past_the_gateway(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    import uvicorn

    seen: dict[str, object] = {}

    def run(_app: object, **kwargs: object) -> None:
        seen.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setattr("prometheus_client.start_http_server", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("stock_prediction.serving.create_app", lambda _name, _directory: _Served())
    monkeypatch.setattr("stock_prediction.api.connection_pool", _Pool)
    monkeypatch.setattr("stock_prediction.api.create_app", lambda _pool, _model, _name: _Served())
    monkeypatch.setattr(cli, "_model_client", lambda _url, _host: HeldConnection(object()))
    monkeypatch.setattr("sys.argv", ["prog", *argv])

    cli.main()

    keep_alive = seen["timeout_keep_alive"]
    assert isinstance(keep_alive, int | float)
    assert keep_alive > 60


class HeldConnection:
    """Hand the test connection to the CLI without closing it afterwards."""

    def __init__(self, connection: object) -> None:
        self.connection = connection

    def __enter__(self) -> object:
        return self.connection

    def __exit__(self, *args: object) -> None:
        return None


def test_score_logs_the_session_and_exits_zero(
    db: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import psycopg

    caplog.set_level(logging.INFO)
    day = pd.Timestamp("2026-12-08")
    connection = db
    assert isinstance(connection, psycopg.Connection)
    connection.execute(
        """
        CREATE TABLE predictions (
            symbol text, session date, prediction double precision NOT NULL,
            model_version integer NOT NULL, PRIMARY KEY (symbol, session)
        )
        """
    )
    connection.execute(
        """
        INSERT INTO predictions (symbol, session, prediction, model_version) VALUES
        ('AAA', %s, 0.04, 3), ('BBB', %s, -0.01, 3), ('CCC', %s, 0.02, 3)
        """,
        (day.date(), day.date(), day.date()),
    )
    history = pd.bdate_range("2026-12-01", periods=8)
    target = pd.DataFrame(
        {
            "symbol": ["ZZZ"] * len(history) + ["AAA", "BBB", "CCC"],
            "date": [*history, day, day, day],
            "target": [0.0] * len(history) + [0.01, -0.03, 0.05],
        }
    )
    target.to_parquet(tmp_path / "target.parquet")
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: HeldConnection(connection))
    monkeypatch.setattr(
        "stock_prediction.registry.learned_until", lambda version: pd.Timestamp("2026-12-01")
    )
    monkeypatch.setattr("sys.argv", ["prog", "score", "--features-dir", str(tmp_path)])

    cli.main()

    assert (
        "2026-12-08  version 3  rank_ic +0.50  mae 2.67%, predicting no change 3.00%  3 stocks"
        in caplog.text
    )
    assert (
        "mean rank_ic of 1 session: +0.50. Below 120 sessions this is mostly luck." in caplog.text
    )


@pytest.fixture
def api_schema(db: object) -> Iterator[object]:
    import psycopg

    from stock_prediction import api

    connection = db
    assert isinstance(connection, psycopg.Connection)
    schema = connection.execute("SELECT current_schema()").fetchone()
    assert schema is not None and isinstance(schema[0], str)
    connection.execute("CREATE SCHEMA api")
    connection.execute("SET search_path TO api")
    connection.execute(api._LOG)
    connection.execute(
        """
        INSERT INTO prediction_log (answered_at, symbol, session, prediction, model_version)
        VALUES ('2026-12-26 10:00:00+00', 'AAA', '2026-12-25', 0.01, 5)
        """
    )
    try:
        yield connection
    finally:
        connection.execute("DROP SCHEMA api CASCADE")
        connection.execute(
            psycopg.sql.SQL("SET search_path TO {}").format(psycopg.sql.Identifier(schema[0]))
        )


def test_save_answers_and_check_answers_run_once(
    api_schema: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import psycopg

    from tests.test_online import write_session

    caplog.set_level(logging.INFO)
    connection = api_schema
    assert isinstance(connection, psycopg.Connection)
    write_session(tmp_path, "2026-12-25", ["AAA"])
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: HeldConnection(connection))
    monkeypatch.setattr(
        "stock_prediction.registry.predict_with",
        lambda version, features: features[["date", "symbol"]].assign(
            prediction=0.01, model_version=version
        ),
    )
    destination = tmp_path / "answers"
    monkeypatch.setattr("sys.argv", ["prog", "save-answers", "--to", str(destination)])
    cli.main()
    saved = pd.read_parquet(destination / "2026-12-26.parquet")
    assert list(saved["symbol"]) == ["AAA"]
    assert list(saved["prediction"]) == [0.01]
    assert "2026-12-26: 1 new answers, 1 in the file" in caplog.text

    monkeypatch.setattr("sys.argv", ["prog", "check-answers", "--source", str(tmp_path)])
    cli.main()
    row = connection.execute(
        "SELECT symbol, answers, different, expected FROM answer_checks"
    ).fetchone()
    assert row == ("AAA", 1, 0, 0.01)
    assert "2026-12-25  version 5  1 answers, all as the pipeline computes" in caplog.text


def test_save_answers_and_check_answers_exit_on_a_wrong_url(
    api_schema: object, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import psycopg

    connection = api_schema
    assert isinstance(connection, psycopg.Connection)
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: HeldConnection(connection))
    monkeypatch.setattr("sys.argv", ["prog", "save-answers", "--to", "ftp://example"])
    with pytest.raises(SystemExit) as save_exit:
        cli.main()
    assert save_exit.value.code == 1
    assert "source must be s3:// or a folder, not ftp://example" in caplog.text

    monkeypatch.setattr("sys.argv", ["prog", "check-answers", "--source", "ftp://example"])
    with pytest.raises(SystemExit) as check_exit:
        cli.main()
    assert check_exit.value.code == 1


def test_materialize_requires_a_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["prog", "materialize"])

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 2


def test_materialize_next_session_requires_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "materialize", "--source", "store", "--next-session", "2026-12-28"],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 2


def test_materialize_missing_session_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    if not os.environ.get("PGHOST"):
        pytest.skip("PostgreSQL is not configured")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "materialize",
            "--source",
            str(tmp_path),
            "--session",
            "2026-12-25",
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert "source has no session 2026-12-25" in caplog.text


def run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["prog", *argv])
    cli.main()


@pytest.mark.usefixtures("code_state")
def test_predict_with_a_missing_feature_exits(
    data: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    version = register_lightgbm(data)
    registry.promote(version, skip_gate=True)
    latest = data.loc[data["date"] == data["date"].max(), ["symbol", "date", *FEATURES]]
    latest.drop(columns="day_of_week").to_parquet(tmp_path / "features.parquet")
    (tmp_path / "universe.yaml").write_text(UNIVERSE, encoding="utf-8")
    out = tmp_path / "out"

    with pytest.raises(SystemExit) as exit_info:
        run(
            monkeypatch,
            "predict",
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(tmp_path / "universe.yaml"),
            "--output-dir",
            str(out),
        )

    assert exit_info.value.code == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert errors == [f"version {version} needs day_of_week, which the features do not have"]
    assert not out.exists()


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (
            ["--symbol", "bbb"],
            "BBB is not a member of the index on 2026-03-31; the members are AAA, CCC",
        ),
        (
            ["--symbol", "AAA", "--session", "2026-03-28"],
            "no features for 2026-03-28; the features file has the sessions "
            "from 2024-07-01 to 2026-03-31",
        ),
        (["--symbol", "AAA", "--session", "2025-06-02"], "membership is unknown before 2026-01-01"),
    ],
)
def test_explain_of_an_unknown_session_or_symbol_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    error: str,
) -> None:
    write_features_and_target(tmp_path)
    (tmp_path / "universe.yaml").write_text(UNIVERSE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, "explain", "--features-dir", ".", "--universe", "universe.yaml", *argv)

    assert exit_info.value.code == 1
    assert error in caplog.text
    assert capsys.readouterr().out == ""


@pytest.fixture
def ready(
    tmp_path: Path, data: pd.DataFrame, code_state: None, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, str, TestClient]:
    version = register_lightgbm(data)
    pass_gate(version)
    latest = data[data["date"] == data["date"].max()]
    folder = tmp_path / "store" / str(latest["date"].iloc[0].date())
    folder.mkdir(parents=True)
    latest[["symbol", "date", *FEATURES]].to_parquet(folder / "features.parquet")
    latest[["symbol", "date"]].assign(prediction=0.0, model_version=version).to_parquet(
        folder / "predictions.parquet"
    )
    model = served(version, tmp_path / "model", registry.MODEL_NAME)
    monkeypatch.setattr(cli, "_model_client", lambda url, host: model)
    return version, str(tmp_path / "store"), model


@pytest.fixture
def verdicts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    written = registry.set_staging

    def spy(version: int, verdict: str) -> None:
        seen.append(verdict)
        written(version, verdict)

    monkeypatch.setattr(registry, "set_staging", spy)
    return seen


@pytest.mark.parametrize("fault", ["passed", "differ", "timeout", "empty"])
def test_smoke_test_writes_the_staging_verdict(
    fault: str,
    ready: tuple[int, str, TestClient],
    verdicts: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    clock: list[float],
) -> None:
    caplog.set_level(logging.INFO)
    version, source, model = ready
    argv = ["smoke-test", "--version", str(version), "--source", source, "--model-url", "http://m"]
    if fault == "differ":

        def alter(row: dict[str, object]) -> dict[str, object]:
            return dict(row, ret_5=float(row["ret_5"]) + 1.0)  # type: ignore[arg-type]

        wrapped = httpx.Client(
            transport=Rewrite(model._transport, rewrite=alter), base_url=str(model.base_url)
        )
        monkeypatch.setattr(cli, "_model_client", lambda url, host: wrapped)
    elif fault == "timeout":
        body = {"name": registry.MODEL_NAME, "ready": True, "version": 0}
        stale = httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)),
            base_url="http://model",
        )
        monkeypatch.setattr(cli, "_model_client", lambda url, host: stale)
        argv += ["--timeout", "2"]
    elif fault == "empty":
        folder = next((tmp_path / "store").iterdir())
        frame = pd.read_parquet(folder / "predictions.parquet")
        frame.iloc[0:0].to_parquet(folder / "predictions.parquet")
    if fault == "passed":
        run(monkeypatch, *argv)
        assert verdicts == ["checking", "passed"]
        assert f"version {version} passed in staging" in caplog.text
        return
    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, *argv)
    assert exit_info.value.code == 1 and verdicts == ["checking", "failed"]
    assert fault != "timeout" or clock[0] >= 2


def test_smoke_test_refuses_another_commit(
    ready: tuple[int, str, TestClient],
    verdicts: list[str],
    monkeypatch: pytest.MonkeyPatch,
    clock: list[float],
) -> None:
    version, source, model = ready
    commit = "abcdef0123456789"
    monkeypatch.setenv("STOCK_PREDICTION_COMMIT", commit)

    def other(_request: httpx.Request, response: httpx.Response) -> httpx.Response:
        if response.request.method != "GET":
            return response
        body = response.json()
        body["commit"] = "1234567890abcdef"
        return httpx.Response(200, json=body)

    wrapped = httpx.Client(
        transport=Rewrite(model._transport, change=other), base_url=str(model.base_url)
    )
    monkeypatch.setattr(cli, "_model_client", lambda url, host: wrapped)
    argv = [
        "smoke-test",
        "--version",
        str(version),
        "--source",
        source,
        "--model-url",
        "http://m",
        "--timeout",
        "2",
    ]

    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, *argv)

    assert exit_info.value.code == 1
    assert verdicts == ["checking", "failed"]
    assert clock[0] >= 2
    tags = mlflow.MlflowClient().get_model_version(registry.MODEL_NAME, str(version)).tags
    assert tags.get(registry.STAGING_TAG) != "passed"
    image = mlflow.MlflowClient().get_registered_model(registry.MODEL_NAME).tags
    assert f"staging_{commit[:12]}" not in image


def test_promote_flags(
    ready: tuple[int, str, TestClient],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    version, _, _ = ready
    run(monkeypatch, "promote", "--version", str(version), "--unserved")
    assert registry.champion() == version
    assert f"champion: version none -> {version}" in caplog.text
    with pytest.raises(SystemExit) as missing:
        run(monkeypatch, "promote", "--version", str(version))
    assert missing.value.code == 1 and "production follows Git" in caplog.text
    with pytest.raises(SystemExit) as both:
        run(monkeypatch, "promote", "--version", "1", "--model-url", "http://m", "--unserved")
    assert both.value.code == 2
    assert registry.champion() == version


@pytest.mark.usefixtures("clock")
def test_promote_with_model_url_moves_the_alias_only_when_served(
    ready: tuple[int, str, TestClient],
    data: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first, _, _ = ready
    run(monkeypatch, "promote", "--version", str(first), "--unserved")
    second = register_lightgbm(data)
    pass_gate(second)
    argv = ["promote", "--version", str(second), "--model-url", "http://m", "--timeout", "2"]
    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, *argv)
    assert exit_info.value.code == 1 and "is not served" in caplog.text
    assert registry.champion() == first
    monkeypatch.setattr(
        cli,
        "_model_client",
        lambda url, host: served(second, tmp_path / "next", registry.MODEL_NAME),
    )
    run(monkeypatch, "promote", "--version", str(second), "--model-url", "http://m")
    assert registry.champion() == second


@pytest.mark.usefixtures("code_state")
def test_check_staging_checks_every_version_and_names_the_one_that_failed(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    first = register_lightgbm(data)
    second = register_lightgbm(data)
    pass_gate(first)
    pass_gate(second)
    registry.set_staging(first, "passed")

    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, "check-staging", "--version", str(first), str(second))

    assert exit_info.value.code == 1
    assert f"version {first} passed in staging" in caplog.text
    assert f"version {second} has not passed in staging" in caplog.text


def _description(version: int) -> str | None:
    found = mlflow.MlflowClient().get_model_version(registry.MODEL_NAME, str(version))
    description: str | None = found.description
    return description


@pytest.mark.usefixtures("code_state")
def test_card_dry_run_prints_and_stores_nothing(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    version = register_lightgbm(data)
    capsys.readouterr()

    run(monkeypatch, "card", "--version", str(version), "--card", str(CARD), "--dry-run")

    printed = capsys.readouterr().out
    assert printed.startswith("Ranks the 30 stocks of the VN30 index by how much their prices")
    assert f"| Learned from | {len(data):,} rows of 3 stocks, 2025-01-01 to 2026-01-30 |" in printed
    assert "$" not in printed
    assert not _description(version)


@pytest.mark.usefixtures("code_state")
def test_card_stores_the_description(
    data: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from stock_prediction.card import fill

    version = register_lightgbm(data)
    capsys.readouterr()

    run(monkeypatch, "card", "--version", str(version), "--card", str(CARD))

    assert capsys.readouterr().out == ""
    assert _description(version) == fill(CARD.read_text(encoding="utf-8"), version)


@pytest.mark.parametrize(
    ("text", "error"),
    [(None, "cannot read the model card"), ("$horizon and $nope\n", "placeholders: $nope")],
)
@pytest.mark.usefixtures("params_file")
def test_train_with_a_bad_card_exits_before_registering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    text: str | None,
    error: str,
) -> None:
    write_features_and_target(tmp_path, signal=0.01)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "stock_prediction.registry.version_tags", lambda files: {"git_dirty": "false"}
    )
    path = tmp_path / "card.md"
    if text is not None:
        path.write_text(text, encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, "train", "--features-dir", ".", "--model", "ridge", "--card", str(path))

    assert exit_info.value.code == 1
    assert error in caplog.text
    assert mlflow.MlflowClient().search_registered_models() == []


def test_propose_dry_run_needs_no_app_credentials(
    ready: tuple[int, str, TestClient],
    data: pd.DataFrame,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    version, _, _ = ready
    data[["symbol", "date", *FEATURES]].to_parquet(tmp_path / "features.parquet")
    (tmp_path / "universe.yaml").write_text(
        "index: TEST\nsize: 3\nbase:\n  effective_from: 2025-01-01\n  symbols: [AAA, BBB, CCC]\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "propose",
            "--version",
            str(version),
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(tmp_path / "universe.yaml"),
            "--dry-run",
        ],
    )

    cli.main()

    assert f"Version {version} passed the gate." in caplog.text


@pytest.mark.parametrize("existed", [False, True])
def test_push_token_writes_a_file_for_its_owner_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    existed: bool,
) -> None:
    caplog.set_level(logging.DEBUG)
    output = tmp_path / "token"
    if existed:
        output.write_text("something longer than the new token", encoding="utf-8")
        output.chmod(0o644)
    monkeypatch.setenv("GITHUB_APP_ID", "123")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", "key-for-tests")
    monkeypatch.setattr(
        "stock_prediction.proposal.push_token", lambda app_id, key: f"token-{app_id}-{key}"
    )

    run(monkeypatch, "push-token", "--output", str(output))

    assert output.read_bytes() == b"token-123-key-for-tests"
    assert output.stat().st_mode & 0o777 == 0o600
    printed = capsys.readouterr()
    assert "key-for-tests" not in printed.out + printed.err + caplog.text


@pytest.mark.parametrize(
    ("variables", "error"),
    [
        ({}, "missing GITHUB_APP_ID and GITHUB_APP_PRIVATE_KEY"),
        ({"GITHUB_APP_ID": "123"}, "missing GITHUB_APP_PRIVATE_KEY"),
    ],
)
def test_push_token_without_the_app_variables_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    variables: dict[str, str],
    error: str,
) -> None:
    monkeypatch.delenv("GITHUB_APP_ID", raising=False)
    monkeypatch.delenv("GITHUB_APP_PRIVATE_KEY", raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, "push-token", "--output", str(tmp_path / "token"))

    assert exit_info.value.code == 1
    assert [record.getMessage() for record in caplog.records] == [error]
    assert not (tmp_path / "token").exists()


@pytest.mark.parametrize("error", [ProposalError("refused"), httpx.ConnectError("refused")])
def test_push_token_that_github_refuses_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    def refuse(_app_id: str, _private_key: str) -> str:
        raise error

    monkeypatch.setenv("GITHUB_APP_ID", "123")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY", "key-for-tests")
    monkeypatch.setattr("stock_prediction.proposal.push_token", refuse)

    with pytest.raises(SystemExit) as exit_info:
        run(monkeypatch, "push-token", "--output", str(tmp_path / "token"))

    assert exit_info.value.code == 1
    assert [record.getMessage() for record in caplog.records] == ["refused"]
    assert not (tmp_path / "token").exists()


UNIVERSE_DRIFT = """\
index: TEST
size: 2
base:
  effective_from: 2026-01-01
  symbols: [S00, S01]
"""


def write_drift_features(folder: Path, scale: float = 1.0) -> pd.DataFrame:
    from stock_prediction.drift import Normal
    from tests.test_drift import reference_frame, usual_session

    reference = reference_frame()
    session = usual_session(reference, Normal.of(reference))
    latest = session.copy()
    latest["ret_5"] = latest["ret_5"] * scale
    earlier = latest.assign(date=latest["date"] - pd.Timedelta(days=1))
    pd.concat([earlier, latest], ignore_index=True).to_parquet(folder / "features.parquet")
    (folder / "universe.yaml").write_text(UNIVERSE_DRIFT, encoding="utf-8")
    return reference


def test_check_drift_requires_exactly_one_way(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["prog", "check-drift"])
    with pytest.raises(SystemExit) as missing:
        cli.main()
    assert missing.value.code == 2

    monkeypatch.setattr(
        "sys.argv", ["prog", "check-drift", "--source", "store", "--features-dir", "features"]
    )
    with pytest.raises(SystemExit) as both:
        cli.main()
    assert both.value.code == 2


def test_check_drift_from_a_source_writes_and_exits_zero(
    db: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import psycopg

    from tests.test_drift import fake_learned, prepare_store, reference_frame

    caplog.set_level(logging.INFO)
    connection = db
    assert isinstance(connection, psycopg.Connection)
    reference = reference_frame()
    day = date(2026, 1, 2)
    prepare_store(connection, tmp_path, reference, [(day, 8)])
    fake_learned(monkeypatch, reference)
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: HeldConnection(connection))
    monkeypatch.setattr("sys.argv", ["prog", "check-drift", "--source", str(tmp_path)])

    cli.main()

    row = connection.execute("SELECT count(*), min(model_version) FROM drift").fetchone()
    assert row == (3, 8)
    assert f"{day}: 3 features compared with version 8" in caplog.text


def test_check_drift_from_a_source_exits_on_a_wrong_url(
    db: object, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import psycopg

    connection = db
    assert isinstance(connection, psycopg.Connection)
    connection.execute(
        """
        CREATE TABLE predictions (
            symbol text, session date, prediction double precision NOT NULL,
            model_version integer NOT NULL, PRIMARY KEY (symbol, session)
        )
        """
    )
    connection.execute("INSERT INTO predictions VALUES ('S00', '2026-01-02', 0.01, 8)")
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: HeldConnection(connection))
    monkeypatch.setattr("sys.argv", ["prog", "check-drift", "--source", "ftp://example"])

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert "source must be s3:// or a folder" in caplog.text


def test_check_drift_from_features_logs_the_table_and_exits_zero_when_unusual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    reference = write_drift_features(tmp_path, scale=100.0)
    monkeypatch.setattr("stock_prediction.registry.champion", lambda: 8)
    monkeypatch.setattr("stock_prediction.registry.learned_from", lambda version: reference)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "check-drift",
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(tmp_path / "universe.yaml"),
        ],
    )

    cli.main()

    assert "usual limit" in caplog.text
    assert "ret_5 is far from what version 8 learned" in caplog.text
    assert "features compared with version 8" in caplog.text


def test_check_drift_from_features_exits_when_the_reference_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    write_drift_features(tmp_path)
    monkeypatch.setattr("stock_prediction.registry.champion", lambda: 8)

    def missing(version: int) -> pd.DataFrame:
        raise registry.NoReferenceError(
            "The run of this version has no copy of the data it learned from."
        )

    monkeypatch.setattr("stock_prediction.registry.learned_from", missing)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "check-drift",
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(tmp_path / "universe.yaml"),
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert "no copy of the data it learned from" in caplog.text


def test_check_drift_from_a_source_exports_when_asked(
    db: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    from tests.test_drift import fake_learned, prepare_store, reference_frame

    connection = db
    assert isinstance(connection, psycopg.Connection)
    reference = reference_frame()
    day = date(2026, 1, 2)
    store = tmp_path / "store"
    export = tmp_path / "export"
    prepare_store(connection, store, reference, [(day, 8)])
    fake_learned(monkeypatch, reference)
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: HeldConnection(connection))
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "check-drift", "--source", str(store), "--export", str(export)],
    )

    cli.main()

    assert (export / day.isoformat() / "compared.parquet").is_file()
    assert (export / "references" / "8.parquet").is_file()


def test_check_drift_from_features_exports_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = write_drift_features(tmp_path)
    export = tmp_path / "export"
    monkeypatch.setattr("stock_prediction.registry.champion", lambda: 8)
    monkeypatch.setattr("stock_prediction.registry.learned_from", lambda version: reference)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "check-drift",
            "--features-dir",
            str(tmp_path),
            "--universe",
            str(tmp_path / "universe.yaml"),
            "--export",
            str(export),
        ],
    )

    cli.main()

    sessions = [path for path in export.iterdir() if path.is_dir() and path.name != "references"]
    assert len(sessions) == 1
    session = pd.read_parquet(sessions[0] / "session.parquet")
    compared = pd.read_parquet(sessions[0] / "compared.parquet")
    assert "symbol" in session.columns
    assert set(compared["model_version"]) == {8}
    assert (export / "references" / "8.parquet").is_file()


def test_promote_of_the_champion_asks_the_server_nothing(
    ready: tuple[int, str, TestClient],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    version, _, _ = ready
    run(monkeypatch, "promote", "--version", str(version), "--unserved")
    since = (
        mlflow.MlflowClient()
        .get_model_version(registry.MODEL_NAME, str(version))
        .tags[registry.SINCE_TAG]
    )
    seen: list[httpx.Request] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(500)

    monkeypatch.setattr(
        cli,
        "_model_client",
        lambda url, host: httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://m"),
    )
    run(monkeypatch, "promote", "--version", str(version), "--model-url", "http://m")

    assert seen == []
    assert f"version {version} is the champion already" in caplog.text
    assert (
        mlflow.MlflowClient()
        .get_model_version(registry.MODEL_NAME, str(version))
        .tags[registry.SINCE_TAG]
        == since
    )


def test_seed_scores_and_compare_scores_write_and_print(
    tmp_path: Path,
    params_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_features_and_target(tmp_path)
    scores = tmp_path / "scores.parquet"
    argv = [
        "prog",
        "seed-scores",
        "--features-dir",
        str(tmp_path),
        "--params",
        str(params_file),
        "--seeds",
        "2",
        "--output",
        str(scores),
    ]
    monkeypatch.setattr("sys.argv", argv)

    cli.main()

    table = pd.read_parquet(scores)
    assert list(table.columns) == ["seed", "symbol", "date", "prediction", "target"]
    assert set(table["seed"]) == {0, 1}

    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["prog", "compare-scores", str(scores), str(scores)])
    cli.main()
    printed = capsys.readouterr().out
    assert printed.startswith("## Is the model better?\n")
    assert "**Exactly the same.**" in printed

    out = tmp_path / "comment.md"
    monkeypatch.setattr(
        "sys.argv", ["prog", "compare-scores", str(scores), str(scores), "--output", str(out)]
    )
    cli.main()
    assert capsys.readouterr().out == ""
    assert out.read_text(encoding="utf-8") == printed


def test_seed_scores_missing_features_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "seed-scores", "--features-dir", str(tmp_path), "--output", str(tmp_path / "s")],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert caplog.text


def test_compare_scores_missing_file_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["prog", "compare-scores", str(tmp_path / "old.parquet"), str(tmp_path / "new.parquet")],
    )

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert caplog.text


FOREIGN_SYMBOLS = [f"S{i:02d}" for i in range(25)]
FOREIGN_UNIVERSE = (
    "index: TEST\nsize: 25\nbase:\n  effective_from: 2026-01-01\n  symbols: ["
    + ", ".join(FOREIGN_SYMBOLS)
    + "]\n"
)
FOREIGN_ROW = {
    "totalBuyVolume": 10,
    "totalBuyTradedAmount": 1_000_000_000,
    "totalSellVolume": 4,
    "totalSellTradedAmount": 400_000_000,
    "foreignerOrderLimitQuantity": 100,
    "time": "2026-04-09 15:00:00",
}


def test_save_foreign_writes_sessions_from_the_price_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from stock_prediction.data.sources import VN_TZ

    caplog.set_level(logging.INFO)
    (tmp_path / "universe.yaml").write_text(FOREIGN_UNIVERSE, encoding="utf-8")
    days = pd.to_datetime(["2026-04-07", "2026-04-08", "2026-04-09"])
    pd.DataFrame({"symbol": "S00", "date": days}).to_parquet(tmp_path / "prices_dnse.parquet")
    destination = tmp_path / "foreign"
    monkeypatch.setattr(dnse_auth, "CREDENTIALS_FILE", tmp_path / "dnse.env")
    monkeypatch.setenv("DNSE_API_KEY", "test-key")
    monkeypatch.setenv("DNSE_API_SECRET", "test-secret")

    class FixedTime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
            return datetime.fromisoformat("2026-04-09T19:00:00+07:00").astimezone(tz)

    def handler(request: httpx.Request) -> httpx.Response:
        symbol = request.url.path.split("/")[2]
        start = datetime.fromtimestamp(int(request.url.params["from"]), VN_TZ).date()
        body = {**FOREIGN_ROW, "symbol": symbol, "time": f"{start.isoformat()} 15:00:00"}
        return httpx.Response(200, json={"foreigners": [body]})

    real_client = httpx.Client

    def fake_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "datetime", FixedTime)
    monkeypatch.setattr(httpx, "Client", fake_client)
    argv = [
        "prog",
        "save-foreign",
        "--to",
        str(destination),
        "--raw-dir",
        str(tmp_path),
        "--universe",
        str(tmp_path / "universe.yaml"),
    ]
    monkeypatch.setattr("sys.argv", argv)

    cli.main()

    assert not (destination / "2026-04-07.parquet").exists()
    first = pd.read_parquet(destination / "2026-04-08.parquet")
    second = pd.read_parquet(destination / "2026-04-09.parquet")
    assert list(first["symbol"]) == FOREIGN_SYMBOLS
    assert list(second["symbol"]) == FOREIGN_SYMBOLS
    assert "2026-04-08: 25 rows" in caplog.text
    assert "2026-04-09: 25 rows" in caplog.text


def test_save_foreign_without_a_key_exits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "universe.yaml").write_text(FOREIGN_UNIVERSE, encoding="utf-8")
    pd.DataFrame({"symbol": "S00", "date": pd.to_datetime(["2026-04-09"])}).to_parquet(
        tmp_path / "prices_dnse.parquet"
    )
    monkeypatch.setattr(dnse_auth, "CREDENTIALS_FILE", tmp_path / "missing.env")
    monkeypatch.delenv("DNSE_API_KEY", raising=False)
    monkeypatch.delenv("DNSE_API_SECRET", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog",
            "save-foreign",
            "--to",
            str(tmp_path / "out"),
            "--raw-dir",
            str(tmp_path),
            "--universe",
            str(tmp_path / "universe.yaml"),
        ],
    )

    with pytest.raises(SystemExit, match="1"):
        cli.main()

    assert "DNSE_API_KEY" in caplog.text
    assert not (tmp_path / "out").exists()
