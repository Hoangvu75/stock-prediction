from datetime import date
from pathlib import Path

import pytest

from stock_prediction.universe import Universe

REAL = Path(__file__).parents[1] / "config" / "universe.yaml"


def test_membership_follows_effective_dates() -> None:
    universe = Universe.load(REAL)

    day_before, change_day = (
        universe.members(date(2026, 5, 12)),
        universe.members(date(2026, 5, 13)),
    )
    assert "DGC" in day_before and "BSR" not in day_before
    assert "BSR" in change_day and "DGC" not in change_day


def test_removed_symbols_are_still_downloaded() -> None:
    universe = Universe.load(REAL)

    assert {"DGC", "PLX", "TPB"} <= set(universe.all_symbols())


def test_unknown_period_is_an_error_not_a_guess() -> None:
    with pytest.raises(ValueError, match="unknown before"):
        Universe.load(REAL).members(date(2020, 1, 1))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("{effective_from: 2026-02-01, add: [C], remove: [XXX]}", "not members"),
        ("{effective_from: 2026-02-01, add: [A], remove: [B]}", "already members"),
        ("{effective_from: 2026-02-01, add: [C, D], remove: [B]}", "expected 2 symbols"),
        ("{effective_from: 2025-12-01, add: [C], remove: [B]}", "chronological"),
    ],
)
def test_invalid_changes_are_rejected(tmp_path: Path, change: str, message: str) -> None:
    path = tmp_path / "universe.yaml"
    path.write_text(
        "index: T\nsize: 2\n"
        "base: {effective_from: 2026-01-01, symbols: [A, B]}\n"
        f"changes: [{change}]\n"
    )

    with pytest.raises(ValueError, match=message):
        Universe.load(path)
