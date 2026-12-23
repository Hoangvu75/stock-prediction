import tomllib
from pathlib import Path

import stock_prediction


def test_installed_version_matches_pyproject() -> None:
    """A stale install would make model lineage point at the wrong code version."""
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]

    assert stock_prediction.__version__ == declared
