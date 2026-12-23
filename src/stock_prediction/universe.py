"""Point-in-time index membership."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Period:
    effective_from: date
    symbols: frozenset[str]


@dataclass(frozen=True)
class Universe:
    index: str
    periods: tuple[Period, ...]

    @classmethod
    def load(cls, path: Path) -> "Universe":
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        size: int = raw["size"]
        base = raw["base"]
        if len(set(base["symbols"])) != len(base["symbols"]):
            raise ValueError("base: duplicate symbols")
        periods = [Period(base["effective_from"], frozenset(base["symbols"]))]

        for change in raw.get("changes") or []:
            current = periods[-1]
            added, removed = set(change["add"]), set(change["remove"])
            when: date = change["effective_from"]
            if when <= current.effective_from:
                raise ValueError(f"{when}: changes must be in chronological order")
            if already := added & current.symbols:
                raise ValueError(f"{when}: already members: {sorted(already)}")
            if missing := removed - current.symbols:
                raise ValueError(f"{when}: not members: {sorted(missing)}")
            periods.append(Period(when, (current.symbols - removed) | added))

        for period in periods:
            if len(period.symbols) != size:
                raise ValueError(
                    f"{period.effective_from}: expected {size} symbols, got {len(period.symbols)}"
                )
        return cls(raw["index"], tuple(periods))

    def members(self, on: date) -> frozenset[str]:
        """Symbols that belonged to the index on a given day."""
        for period in reversed(self.periods):
            if period.effective_from <= on:
                return period.symbols
        raise ValueError(f"membership is unknown before {self.periods[0].effective_from}")

    def all_symbols(self) -> list[str]:
        """Every symbol that was ever a member, so removed stocks keep their history."""
        return sorted(frozenset[str]().union(*(p.symbols for p in self.periods)))
