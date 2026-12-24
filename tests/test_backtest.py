import numpy as np
import pandas as pd
import pytest

from stock_prediction.backtest import FEE, SALE_TAX, backtest, summarise, yearly

DAYS = pd.bdate_range("2024-12-02", periods=40)


def prices(growth: dict[str, float]) -> pd.DataFrame:
    """Opens that grow by a fixed share per session."""
    frames = [
        pd.DataFrame(
            {"symbol": symbol, "date": DAYS, "open": 100 * (1 + g) ** np.arange(len(DAYS))}
        )
        for symbol, g in growth.items()
    ]
    return pd.concat(frames, ignore_index=True)


def predictions(values: dict[str, float], model: str = "m") -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame({"model": model, "symbol": symbol, "date": DAYS, "prediction": value})
            for symbol, value in values.items()
        ],
        ignore_index=True,
    )


def test_holds_the_highest_predictions_and_pays_for_every_trade() -> None:
    growth = {"AAA": 0.01, "BBB": 0.02, "CCC": -0.01}
    wanted = predictions({"AAA": 0.3, "BBB": 0.2, "CCC": 0.1})
    # CCC replaces AAA from the second purchase of the first portfolio on
    later = (wanted["symbol"] == "CCC") & (wanted["date"] >= DAYS[5])
    wanted.loc[later, "prediction"] = 0.4
    wanted.loc[(wanted["symbol"] == "AAA") & (wanted["date"] >= DAYS[5]), "prediction"] = 0.0

    periods = backtest(wanted, prices(growth), top=2)

    first = periods[periods["start"] == 0].reset_index(drop=True)
    assert first["date"].tolist() == list(DAYS[:34:5])
    before, after = (1.01**5 + 1.02**5) / 2 - 1, (0.99**5 + 1.02**5) / 2 - 1
    assert first["gross"].tolist() == pytest.approx([before] + [after] * 6)
    costs = [FEE, 0.5 * FEE + 0.5 * (FEE + SALE_TAX), 0.0]
    assert first["net"].tolist()[:3] == pytest.approx(
        [(1 - cost) * (1 + gross) - 1 for cost, gross in zip(costs, first["gross"], strict=False)]
    )
    summary = summarise(periods)
    assert (summary["annual_net"] < summary["annual_gross"]).all()


def test_trades_at_the_open_after_the_prediction() -> None:
    market = prices({"AAA": 0.0, "BBB": 0.0})
    # a jump between two opens belongs only to those who bought before it
    market.loc[(market["symbol"] == "AAA") & (market["date"] >= DAYS[11]), "open"] = 200.0

    periods = backtest(predictions({"AAA": 1.0, "BBB": 0.0}), market, top=1)

    gains = periods.set_index("date")["gross"].sort_index()
    # bought at the open of session i + 1 and sold at that of i + 6
    assert gains[gains > 0].index.tolist() == list(DAYS[5:10])
    assert (gains[gains > 0] == 1.0).all()


def test_equal_predictions_hold_the_whole_market() -> None:
    growth = {"AAA": 0.01, "BBB": 0.0, "CCC": -0.02}

    periods = backtest(predictions(dict.fromkeys(growth, 0.0)), prices(growth), top=2)

    expected = np.mean([(1 + g) ** 5 - 1 for g in growth.values()])
    assert periods["gross"].to_numpy() == pytest.approx(expected)
    # nothing is traded after the first purchase
    assert summarise(periods).loc["m", "turnover"] == pytest.approx(0)


def test_a_stock_without_a_price_to_sell_at_is_not_bought() -> None:
    market = prices({"AAA": 0.05, "BBB": 0.01})
    market = market[(market["symbol"] == "BBB") | (market["date"] < DAYS[10])]

    periods = backtest(predictions({"AAA": 1.0, "BBB": 0.0}), market, top=1)

    gains = periods.set_index("date")["gross"].sort_index()
    assert gains[DAYS[3]] == pytest.approx(1.05**5 - 1)
    assert gains[DAYS[4]] == pytest.approx(1.01**5 - 1)


def test_summary_by_hand() -> None:
    periods = pd.DataFrame(
        {
            "model": "m",
            "start": 0,
            "date": pd.to_datetime(["2024-12-20", "2024-12-27", "2025-01-03"]),
            "gross": [0.10, -0.20, 0.05],
            "net": [0.10, -0.20, 0.05],
            "bought": [1.0, 0.4, 0.2],
        }
    )

    summary = summarise(periods).loc["m"]

    assert summary["annual_net"] == pytest.approx((1.1 * 0.8 * 1.05) ** (250 / 15) - 1)
    assert summary["turnover"] == pytest.approx(0.3)
    assert summary["max_drawdown"] == pytest.approx(-0.2)
    assert yearly(periods)["m"].to_dict() == pytest.approx({2024: 1.1 * 0.8 - 1, 2025: 0.05})
