from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from stock_prediction.comparison import COLUMNS, comment, compare, seed_scores
from stock_prediction.evaluation import score
from stock_prediction.features import FEATURES

PARAMS = {
    "n_estimators": 8,
    "learning_rate": 0.1,
    "num_leaves": 4,
    "min_child_samples": 5,
    "colsample_bytree": 0.5,
}
SESSIONS = pd.bdate_range("2021-01-04", "2026-01-30")
SYMBOLS = ["AAA", "BBB", "CCC"]
HAND_SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]


def training_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([SYMBOLS, SESSIONS], names=["symbol", "date"])
    values = rng.normal(0, 1, (len(index), len(FEATURES)))
    data = pd.DataFrame(values, index=index, columns=list(FEATURES)).reset_index()
    data["target"] = 0.02 * data["ret_5"] + rng.normal(0, 0.03, len(data))
    return data


def _follow(strength: float, targets: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    if strength > 0:
        return targets.copy()
    if strength < 0:
        return -targets
    return np.zeros_like(targets)


def predictions_table(
    ranking: float | list[float],
    sessions: int = 24,
    seeds: int = 2,
    symbols: list[str] | None = None,
    start: str = "2022-01-03",
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Hand-made predictions. ranking 1 follows the answers, 0 is silent, -1 reverses them."""
    names = HAND_SYMBOLS if symbols is None else symbols
    days = pd.bdate_range(start, periods=sessions)
    targets = np.tile(np.arange(len(names), dtype="float64"), sessions)
    generator = np.random.default_rng(0) if rng is None else rng
    rows = []
    for seed in range(seeds):
        if isinstance(ranking, list) and len(ranking) == seeds:
            daily = np.full(sessions, float(ranking[seed]))
        elif isinstance(ranking, list):
            daily = np.asarray(ranking, dtype="float64")
        else:
            daily = np.full(sessions, float(ranking))
        prediction = np.concatenate(
            [_follow(float(daily[day]), targets[: len(names)]) for day in range(sessions)]
        )
        if noise:
            prediction = prediction + generator.normal(0, noise, len(prediction))
        rows.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "symbol": np.tile(names, sessions),
                    "date": np.repeat(days, len(names)),
                    "prediction": prediction,
                    "target": targets,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def without_rows(table: pd.DataFrame, symbol: str, day: pd.Timestamp) -> pd.DataFrame:
    keep = ~((table["symbol"] == symbol) & (table["date"] == day))
    return table.loc[keep].reset_index(drop=True)


def _sparse_ranking(follow: int, sessions: int) -> list[float]:
    ranking = [0.0] * sessions
    step = max(sessions // max(follow, 1), 1)
    placed = 0
    for index in range(0, sessions, step):
        if placed >= follow:
            break
        ranking[index] = 1.0
        placed += 1
    return ranking


def noisy_pair(
    old_follow: int, new_follow: int, sessions: int = 80
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two sides of noise that follow the answers on so many of the sessions."""
    rng = np.random.default_rng(1)
    symbols = [f"S{i}" for i in range(8)]
    old, new = (
        predictions_table(
            _sparse_ranking(follow, sessions),
            sessions=sessions,
            symbols=symbols,
            noise=0.05,
            rng=rng,
        )
        for follow in (old_follow, new_follow)
    )
    return old, new


@pytest.fixture(scope="module")
def two_seeds() -> pd.DataFrame:
    return seed_scores(training_data(), PARAMS, 2)


def test_the_same_seed_gives_the_same_scores(two_seeds: pd.DataFrame) -> None:
    again = seed_scores(training_data(), PARAMS, 2)

    pd.testing.assert_frame_equal(again, two_seeds)


def test_another_seed_changes_the_scores(two_seeds: pd.DataFrame) -> None:
    first = two_seeds[two_seeds["seed"] == 0]["prediction"].to_numpy()
    second = two_seeds[two_seeds["seed"] == 1]["prediction"].to_numpy()

    assert not np.array_equal(first, second)


def test_seed_scores_has_one_row_per_seed_and_prediction(two_seeds: pd.DataFrame) -> None:
    assert list(two_seeds.columns) == COLUMNS
    assert set(two_seeds["seed"]) == {0, 1}
    assert (two_seeds.groupby(["seed", "date"], observed=True).size() == len(SYMBOLS)).all()
    assert two_seeds["date"].nunique() >= 20
    assert two_seeds["seed"].dtype == np.dtype("int16")
    assert isinstance(two_seeds["symbol"].dtype, pd.CategoricalDtype)


def test_mean_and_lowest_highest_on_a_hand_made_table() -> None:
    old = predictions_table([0.0, 1.0])
    new = predictions_table([1.0, 0.0])

    result = compare(old, new)

    assert result.old_mean == pytest.approx(0.5)
    assert result.new_mean == pytest.approx(0.5)
    assert result.old_low == pytest.approx(0.0)
    assert result.old_high == pytest.approx(1.0)
    assert result.new_low == pytest.approx(0.0)
    assert result.new_high == pytest.approx(1.0)
    assert result.old_sessions == 24
    assert result.old_rows == 24 * len(HAND_SYMBOLS)
    assert result.shared_rows == result.old_rows
    assert result.same_answers
    assert result.difference == pytest.approx(0.0)


def test_comment_nobody_can_tell() -> None:
    text = comment(compare(*noisy_pair(4, 4)))

    assert text.startswith("## Is the model better?\n")
    assert "| | main | this pull request |" in text
    assert "`rank_ic`, average of 2 trainings" in text
    assert "**Nobody can tell.**" in text
    assert "Decide by the reason for the change, not by the score." in text
    for word in ("bootstrap", "confidence interval", "significant"):
        assert word not in text.lower()


def test_comment_when_nothing_changed() -> None:
    table = predictions_table(0.0)
    text = comment(compare(table, table))

    assert "**Exactly the same.**" in text
    assert "luck" not in text


def test_comment_probably_better() -> None:
    text = comment(compare(*noisy_pair(0, 8)))

    assert "**Probably better.**" in text
    assert "Ask how many ideas were tried before this one." in text


def test_comment_probably_worse() -> None:
    text = comment(compare(*noisy_pair(4, 0)))

    assert "**Probably worse.**" in text
    assert "A repair of a wrong number can still be right to merge." in text


def test_comment_too_good_to_be_true() -> None:
    text = comment(compare(predictions_table(0.0), predictions_table(1.0)))

    assert "**Too good to be true.**" in text
    assert "Look for a feature that knows the future before anything else." in text


def test_missing_session_still_compares_and_is_mentioned() -> None:
    old = predictions_table(1.0, sessions=24)
    last = old["date"].max()
    new = old[old["date"] < last].reset_index(drop=True)

    result = compare(old, new)
    text = comment(result)

    assert result.old_sessions == 24
    assert result.new_sessions == 23
    assert result.shared_rows == 23 * len(HAND_SYMBOLS)
    assert "Compared on the 92 predictions that both sides have." in text
    assert "This pull request has no prediction for 4 that main has." in text
    assert "**The scores cannot be compared.**" not in text


def test_missing_rows_on_main_are_mentioned() -> None:
    new = predictions_table(0.0, sessions=24)
    day = new["date"].iloc[0]
    old = without_rows(without_rows(new, "AAA", day), "BBB", day)

    result = compare(old, new)
    text = comment(result)

    assert result.shared_rows == result.new_rows - 2
    assert "Compared on the 94 predictions that both sides have." in text
    assert "Main has no prediction for 2 that this pull request has." in text
    assert "This pull request has no prediction" not in text


def test_score_uses_only_the_shared_rows() -> None:
    old = predictions_table(1.0, sessions=24)
    extra_days = pd.bdate_range("2022-01-03", periods=24)
    extra = pd.concat(
        [
            pd.DataFrame(
                {
                    "seed": seed,
                    "symbol": "ZZZ",
                    "date": extra_days,
                    "prediction": -10.0,
                    "target": 10.0,
                }
            )
            for seed in range(2)
        ],
        ignore_index=True,
    )
    new = pd.concat([old, extra], ignore_index=True)
    shared_only = score(old[old["seed"] == 0], ["date"])["rank_ic"].mean()
    with_extra = score(new[new["seed"] == 0], ["date"])["rank_ic"].mean()

    result = compare(old, new)

    assert with_extra != pytest.approx(shared_only)
    assert result.new_mean == pytest.approx(shared_only)
    assert result.old_mean == pytest.approx(shared_only)
    assert result.shared_rows == result.old_rows


def test_cannot_compare_when_the_answers_change() -> None:
    old = predictions_table(0.0)
    new = predictions_table(0.0)
    new = new.copy()
    new.loc[new.index[0], "target"] = float(new["target"].iloc[0]) + 1.0

    result = compare(old, new)

    assert not result.same_answers
    assert "**The scores cannot be compared.**" in comment(result)
    assert "different answers (`target`)" in comment(result)


def test_too_good_is_reported_when_rows_or_answers_differ() -> None:
    old = predictions_table(0.0, sessions=24)
    new = predictions_table(1.0, sessions=24)
    day = new["date"].iloc[0]
    missing = without_rows(new, "AAA", day)
    changed = new.copy()
    changed.loc[changed.index[0], "target"] = float(changed["target"].iloc[0]) + 0.5

    missing_text = comment(compare(old, missing))
    changed_text = comment(compare(old, changed))

    assert "**Too good to be true.**" in missing_text
    assert "**Too good to be true.**" in changed_text
    assert "**The scores cannot be compared.**" not in changed_text


def test_the_interval_contains_the_true_difference_for_noise() -> None:
    old, new = noisy_pair(4, 4)
    result = compare(old, new)

    assert result.low <= 0.0 <= result.high


def test_the_interval_excludes_zero_for_a_large_constant_difference() -> None:
    old, new = noisy_pair(0, 8)
    result = compare(old, new)

    assert result.low > 0
    assert result.difference > 0


def one_seed(ranking: float | list[float], sessions: int) -> pd.DataFrame:
    return predictions_table(ranking, sessions=sessions, seeds=1)


def test_the_interval_is_as_wide_as_the_noise_makes_it() -> None:
    rng = np.random.default_rng(3)
    symbols = [f"S{i:02d}" for i in range(26)]
    sessions = 1000
    old = predictions_table(0.0, sessions=sessions, seeds=1, symbols=symbols)
    new = predictions_table(0.0, sessions=sessions, seeds=1, symbols=symbols, rng=rng, noise=1.0)
    new = new.copy()
    new["prediction"] = rng.normal(0, 1, len(new))

    result = compare(old, new)
    daily = score(new, ["date"])["rank_ic"]
    width = 2 * 1.96 * float(daily.std(ddof=0)) / sessions**0.5

    assert result.high - result.low == pytest.approx(width, rel=0.15)


def test_sessions_in_a_row_are_drawn_together() -> None:
    # Every 20 sessions in a row have the same mean, so drawing them together leaves no doubt
    pattern = [1.0] * 11 + [-1.0] * 9
    ranking = (pattern * 20)[:400]
    old = one_seed(0.0, 400)
    new = one_seed(ranking, 400)

    result = compare(old, new)

    assert result.low == pytest.approx(0.1)
    assert result.high == pytest.approx(0.1)


def test_compare_refuses_an_empty_side() -> None:
    empty = predictions_table(0.0).iloc[0:0]

    with pytest.raises(ValueError, match="no scores"):
        compare(empty, predictions_table(0.0))
    with pytest.raises(ValueError, match="no scores"):
        compare(predictions_table(0.0), empty)


def test_compare_refuses_fewer_than_20_common_sessions() -> None:
    with pytest.raises(ValueError, match="need 20"):
        compare(predictions_table(0.0, sessions=19), predictions_table(0.0, sessions=19))


def test_compare_refuses_seeds_that_do_not_share_rows() -> None:
    table = predictions_table(0.0)
    broken = table[~((table["seed"] == 1) & (table["symbol"] == "AAA"))].reset_index(drop=True)

    with pytest.raises(ValueError, match="same rows"):
        compare(broken, table)


def test_seed_scores_needs_a_seed() -> None:
    with pytest.raises(ValueError, match="at least one seed"):
        seed_scores(training_data(), PARAMS, 0)


def test_comment_matches_the_shape_of_the_example() -> None:
    text = comment(compare(predictions_table([0.0, 1.0]), predictions_table([1.0, 0.0])))
    lines = text.splitlines()

    assert lines[0] == "## Is the model better?"
    assert lines[2] == "| | main | this pull request |"
    assert lines[3] == "| --- | --- | --- |"
    assert lines[4].startswith("| `rank_ic`, average of 2 trainings |")
    assert lines[5].startswith("| Lowest and highest of the 2 |")
    assert lines[6].startswith("| Sessions, predictions |")
    assert lines[8].startswith("**")


def test_scores_file_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "scores.parquet"
    table = predictions_table(0.0)
    table.to_parquet(path, index=False)

    result = compare(pd.read_parquet(path), pd.read_parquet(path))

    assert result.same_answers
    assert result.difference == pytest.approx(0.0)
