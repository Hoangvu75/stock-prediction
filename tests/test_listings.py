from datetime import date
from pathlib import Path

import pytest

from stock_prediction.listings import Exchange, Listing, load_listings

REAL = Path(__file__).parents[1] / "config" / "listings.yaml"


def test_real_listings_load_with_their_previous_exchange() -> None:
    listings = load_listings(REAL)

    assert listings["ACB"] == Listing(Exchange.HNX, date(2020, 12, 9))
    assert listings["BSR"].before is Exchange.UPCOM
    assert "VCB" not in listings


def test_unknown_exchange_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "listings.yaml"
    path.write_text("AAA: { before: NYSE, hose_since: 2020-01-02 }\n", encoding="utf-8")

    with pytest.raises(ValueError, match="NYSE"):
        load_listings(path)
