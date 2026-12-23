import pandas as pd
import pytest

from stock_prediction.target import HORIZON, build_target

DAYS = pd.bdate_range("2026-01-05", periods=8)


def prices() -> pd.DataFrame:
    closes = {"AAA": [10.0, 11, 12, 13, 14, 15, 16, 17], "BBB": [100.0, 90, 80, 70, 60, 50, 40, 30]}
    frames = [
        pd.DataFrame(
            {
                "symbol": symbol,
                "date": DAYS,
                **{column: values for column in ("open", "high", "low", "close")},
                "volume": 100,
            }
        )
        for symbol, values in closes.items()
    ]
    return pd.concat(frames, ignore_index=True)


def test_hand_computed_target() -> None:
    target = build_target(prices())

    aaa = target[target["symbol"] == "AAA"]
    assert aaa["target"].tolist() == pytest.approx([15 / 10 - 1, 16 / 11 - 1, 17 / 12 - 1])
    assert build_target(prices(), horizon=1)["target"].iloc[0] == pytest.approx(11 / 10 - 1)


def test_last_sessions_have_no_target() -> None:
    target = build_target(prices())

    assert list(target.columns) == ["symbol", "date", "target"]
    for symbol in ("AAA", "BBB"):
        assert target.loc[target["symbol"] == symbol, "date"].tolist() == list(DAYS[:-HORIZON])


def test_suspension_counts_as_sessions() -> None:
    suspended = (prices()["symbol"] == "AAA") & (prices()["date"] == DAYS[5])

    target = build_target(prices()[~suspended])

    aaa = target[target["symbol"] == "AAA"].set_index("date")["target"]
    # DAYS[0] would need the close of the missing session
    assert aaa.index.tolist() == [DAYS[1], DAYS[2]]
    assert aaa[DAYS[1]] == pytest.approx(16 / 11 - 1)


def test_target_never_uses_another_symbol() -> None:
    both = build_target(prices())
    alone = build_target(prices().loc[lambda df: df["symbol"] == "AAA"])

    pd.testing.assert_frame_equal(both[both["symbol"] == "AAA"], alone)


def test_target_ignores_row_order() -> None:
    expected = build_target(prices())

    assert expected.index.equals(pd.RangeIndex(len(expected)))
    pd.testing.assert_frame_equal(build_target(prices().sample(frac=1, random_state=0)), expected)
