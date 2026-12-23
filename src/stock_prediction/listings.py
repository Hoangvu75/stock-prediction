"""Which exchange each stock traded on, for stocks that moved to HOSE."""

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml


class Exchange(StrEnum):
    HOSE = "HOSE"
    HNX = "HNX"
    UPCOM = "UPCOM"


@dataclass(frozen=True)
class Listing:
    before: Exchange
    hose_since: date


def load_listings(path: Path) -> dict[str, Listing]:
    """Listings by symbol. A symbol that is missing has always been on HOSE."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        symbol: Listing(Exchange(entry["before"]), entry["hose_since"])
        for symbol, entry in raw.items()
    }
