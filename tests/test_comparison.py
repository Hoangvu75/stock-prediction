from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_prediction.comparison import comment, compare, seed_scores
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


def training_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([SYMBOLS, SESSIONS], names=["symbol", "date"])
    values = rng.normal(0, 1, (len(index), len(FEATURES)))
    data = pd.DataFrame(values, index=index, columns=list(FEATURES)).reset_index()
    data["target"] = 0.02 * data["ret_5"] + rng.normal(0, 0.03, len(data))
    return data


def scores_table(
    rank_ic: float | list[float],
    sessions: int = 24,
    seeds: int = 2,
    stocks: int = 3,
    target_sum: float = 0.1,
    start: str = "2022-01-03",
) -> pd.DataFrame:
    days = pd.bdate_range(start, periods=sessions)
    rows = []
    for seed in range(seeds):
        values = rank_ic if isinstance(rank_ic, list) else [rank_ic + 0.01 * seed] * sessions
        if isinstance(rank_ic, list) and len(rank_ic) == seeds:
            values = [rank_ic[seed]] * sessions
        rows.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "date": days,
                    "rank_ic": values,
                    "stocks": stocks,
                    "target_sum": target_sum,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def noisy_pair(shift: float, sessions: int = 80) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2022-01-03", periods=sessions)
    old_rows, new_rows = [], []
    for seed in range(2):
        noise = rng.normal(0, 0.01, sessions)
        old_rows.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "date": days,
                    "rank_ic": 0.04 + noise,
                    "stocks": 3,
                    "target_sum": 0.1,
                }
            )
        )
        new_rows.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "date": days,
                    "rank_ic": 0.04 + shift + rng.normal(0, 0.01, sessions),
                    "stocks": 3,
                    "target_sum": 0.1,
                }
            )
        )
    return pd.concat(old_rows, ignore_index=True), pd.concat(new_rows, ignore_index=True)


@pytest.fixture(scope="module")
def two_seeds() -> pd.DataFrame:
    return seed_scores(training_data(), PARAMS, 2)


def test_the_same_seed_gives_the_same_scores(two_seeds: pd.DataFrame) -> None:
    again = seed_scores(training_data(), PARAMS, 2)

    pd.testing.assert_frame_equal(again, two_seeds)


def test_another_seed_changes_the_scores(two_seeds: pd.DataFrame) -> None:
    first = two_seeds[two_seeds["seed"] == 0]["rank_ic"].to_numpy()
    second = two_seeds[two_seeds["seed"] == 1]["rank_ic"].to_numpy()

    assert not np.array_equal(first, second)


def test_seed_scores_has_one_row_per_seed_and_session(two_seeds: pd.DataFrame) -> None:
    assert list(two_seeds.columns) == ["seed", "date", "rank_ic", "stocks", "target_sum"]
    assert set(two_seeds["seed"]) == {0, 1}
    assert (two_seeds["stocks"] == len(SYMBOLS)).all()
    assert two_seeds["date"].nunique() >= 20


def test_mean_and_lowest_highest_on_a_hand_made_table() -> None:
    old = scores_table([0.02, 0.06])
    new = scores_table([0.03, 0.05])

    result = compare(old, new)

    assert result.old_mean == pytest.approx(0.04)
    assert result.new_mean == pytest.approx(0.04)
    assert result.old_low == pytest.approx(0.02)
    assert result.old_high == pytest.approx(0.06)
    assert result.new_low == pytest.approx(0.03)
    assert result.new_high == pytest.approx(0.05)
    assert result.old_sessions == 24
    assert result.old_rows == 24 * 3
    assert result.same_exam
    assert result.difference == pytest.approx(0.0)


def test_comment_nobody_can_tell() -> None:
    text = comment(compare(*noisy_pair(0.0)))

    assert text.startswith("## Is the model better?\n")
    assert "| | main | this pull request |" in text
    assert "`rank_ic`, average of 2 trainings" in text
    assert "**Nobody can tell.**" in text
    assert "Decide by the reason for the change, not by the score." in text
    for word in ("bootstrap", "confidence interval", "significant"):
        assert word not in text.lower()


def test_comment_when_nothing_changed() -> None:
    text = comment(compare(scores_table(0.04), scores_table(0.04)))

    assert "**Exactly the same.**" in text
    assert "luck" not in text


def test_comment_probably_better() -> None:
    text = comment(compare(*noisy_pair(0.05)))

    assert "**Probably better.**" in text
    assert "Ask how many ideas were tried before this one." in text


def test_comment_probably_worse() -> None:
    text = comment(compare(*noisy_pair(-0.05)))

    assert "**Probably worse.**" in text
    assert "A repair of a wrong number can still be right to merge." in text


def test_comment_too_good_to_be_true() -> None:
    text = comment(compare(scores_table(0.04), scores_table(0.2)))

    assert "**Too good to be true.**" in text
    assert "Look for a feature that knows the future before anything else." in text


def test_comment_cannot_compare_when_a_session_is_missing() -> None:
    old = scores_table(0.04, sessions=24)
    new = scores_table(0.04, sessions=23)

    result = compare(old, new)
    text = comment(result)

    assert not result.same_exam
    assert "sessions" in result.differs
    assert "**The scores cannot be compared.**" in text


def test_cannot_compare_when_the_number_of_stocks_differs() -> None:
    result = compare(scores_table(0.04, stocks=3), scores_table(0.04, stocks=4))

    assert not result.same_exam
    assert "number of stocks" in result.differs
    assert "**The scores cannot be compared.**" in comment(result)


def test_cannot_compare_when_the_answers_change() -> None:
    result = compare(scores_table(0.04, target_sum=0.1), scores_table(0.04, target_sum=0.2))

    assert not result.same_exam
    assert "the answers" in result.differs
    assert "**The scores cannot be compared.**" in comment(result)


def test_the_interval_contains_the_true_difference_for_noise() -> None:
    old, new = noisy_pair(0.0)
    result = compare(old, new)

    assert result.low <= 0.0 <= result.high


def test_the_interval_excludes_zero_for_a_large_constant_difference() -> None:
    old, new = noisy_pair(0.05)
    result = compare(old, new)

    assert result.low > 0
    assert result.difference > 0


def one_seed(values: np.ndarray) -> pd.DataFrame:
    return scores_table(values.tolist(), sessions=len(values), seeds=1)


def test_the_interval_is_as_wide_as_the_noise_makes_it() -> None:
    noise = np.random.default_rng(3).normal(0, 0.2, 1000)

    result = compare(one_seed(np.zeros(1000)), one_seed(noise))

    # Without any overlap between the sessions, the formula for a mean holds
    assert result.high - result.low == pytest.approx(2 * 1.96 * 0.2 / 1000**0.5, rel=0.15)


def test_sessions_in_a_row_are_drawn_together() -> None:
    # Every 20 sessions in a row have the same mean, so drawing them together leaves no doubt
    wave = np.sin(np.arange(400) * 2 * np.pi / 20)

    result = compare(one_seed(np.zeros(400)), one_seed(0.03 + wave))

    assert result.low == pytest.approx(0.03)
    assert result.high == pytest.approx(0.03)


def test_compare_refuses_an_empty_side() -> None:
    empty = scores_table(0.04).iloc[0:0]

    with pytest.raises(ValueError, match="no scores"):
        compare(empty, scores_table(0.04))
    with pytest.raises(ValueError, match="no scores"):
        compare(scores_table(0.04), empty)


def test_compare_refuses_fewer_than_20_common_sessions() -> None:
    with pytest.raises(ValueError, match="need 20"):
        compare(scores_table(0.04, sessions=19), scores_table(0.04, sessions=19))


def test_seed_scores_needs_a_seed() -> None:
    with pytest.raises(ValueError, match="at least one seed"):
        seed_scores(training_data(), PARAMS, 0)


def test_comment_matches_the_shape_of_the_example() -> None:
    text = comment(compare(scores_table([0.0383, 0.0482]), scores_table([0.0390, 0.0471])))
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
    table = scores_table(0.04)
    table.to_parquet(path, index=False)

    result = compare(pd.read_parquet(path), pd.read_parquet(path))

    assert result.same_exam
    assert result.difference == pytest.approx(0.0)
