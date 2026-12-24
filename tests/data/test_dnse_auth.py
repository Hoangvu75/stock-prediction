from datetime import datetime
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from stock_prediction.data import dnse_auth
from stock_prediction.data.dnse_auth import DnseAuth, MissingCredentialsError

NAMES = ("DNSE_API_KEY", "DNSE_API_SECRET")


@pytest.fixture(autouse=True)
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keeps the tests away from the real key."""
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "dnse.env"
    monkeypatch.setattr(dnse_auth, "CREDENTIALS_FILE", path)
    return path


def signed(auth: DnseAuth) -> httpx.Headers:
    request = httpx.Request("GET", "https://openapi.dnse.com.vn/price/ohlc?symbol=FPT")
    return next(auth.auth_flow(request)).headers


def test_signature_matches_the_official_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:  # type: ignore[override]
            return datetime.fromisoformat("2026-12-24T09:00:00+00:00")

    monkeypatch.setattr(dnse_auth, "datetime", FixedTime)
    monkeypatch.setattr(dnse_auth, "uuid4", lambda: UUID(int=0))

    headers = signed(DnseAuth("test-key", "test-secret"))

    # Computed with build_signature() from the SDK
    expected = "LbLjX%2BbSrazJ4qX6zb%2FTDlm1HXL%2BI03CE6X%2B6umWWME%3D"
    assert headers["Date"] == "Thu, 24 Dec 2026 09:00:00 GMT"
    assert headers["X-Signature"] == (
        'Signature keyId="test-key",algorithm="hmac-sha256",headers="(request-target) date",'
        f'signature="{expected}",nonce="{"0" * 32}"'
    )


def test_the_secret_is_never_sent() -> None:
    assert "test-secret" not in str(signed(DnseAuth("test-key", "test-secret")).multi_items())


def test_environment_wins_over_the_file(file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file.write_text("DNSE_API_KEY='from-file'\nDNSE_API_SECRET='s'\n", encoding="utf-8")
    assert signed(DnseAuth.load())["x-api-key"] == "from-file"

    monkeypatch.setenv("DNSE_API_KEY", "from-env")
    assert signed(DnseAuth.load())["x-api-key"] == "from-env"


@pytest.mark.parametrize("content", ["", "DNSE_API_KEY=k\n", "DNSE_API_KEY=k\nDNSE_API_SECRET=\n"])
def test_missing_credentials_are_explained(file: Path, content: str) -> None:
    file.write_text(content, encoding="utf-8")

    with pytest.raises(MissingCredentialsError, match="DNSE_API_SECRET must be set"):
        DnseAuth.load()
