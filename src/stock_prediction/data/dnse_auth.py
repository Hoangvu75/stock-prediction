"""Request signing for DNSE's OpenAPI, the same as in its SDK (github.com/dnse-tech/openapi-sdk)."""

import base64
import hashlib
import hmac
import os
from collections.abc import Generator
from datetime import UTC, datetime
from email.utils import format_datetime
from pathlib import Path
from typing import Self
from urllib.parse import quote
from uuid import uuid4

import httpx
from dotenv import dotenv_values

API_VERSION = "2026-07-23"
CREDENTIALS_FILE = Path.home() / ".config" / "stock-prediction" / "dnse.env"


class MissingCredentialsError(Exception):
    """There is no API key to sign with."""


class DnseAuth(httpx.Auth):
    """Proves that we hold the secret without sending it.

    DNSE accepts a signature only once. httpx runs auth_flow for every request, so a retry gets
    a new one.
    """

    def __init__(self, key: str, secret: str) -> None:
        self._key = key
        self._secret = secret.encode()

    @classmethod
    def load(cls) -> Self:
        """Use the environment, as in the cluster, or else the file on a developer's machine."""
        values = {**dotenv_values(CREDENTIALS_FILE), **os.environ}
        key, secret = values.get("DNSE_API_KEY"), values.get("DNSE_API_SECRET")
        if not key or not secret:
            raise MissingCredentialsError(
                f"DNSE_API_KEY and DNSE_API_SECRET must be set, or stored in {CREDENTIALS_FILE}"
            )
        return cls(key, secret)

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response]:
        sent_at = format_datetime(datetime.now(UTC), usegmt=True)
        nonce = uuid4().hex
        # The query string is not part of what DNSE signs
        target = f"{request.method.lower()} {request.url.path}"
        message = f"(request-target): {target}\ndate: {sent_at}\nnonce: {nonce}"
        digest = hmac.new(self._secret, message.encode(), hashlib.sha256).digest()
        signature = quote(base64.b64encode(digest), safe="")

        request.headers["Date"] = sent_at
        request.headers["version"] = API_VERSION
        request.headers["x-api-key"] = self._key
        request.headers["X-Signature"] = (
            f'Signature keyId="{self._key}",algorithm="hmac-sha256",'
            f'headers="(request-target) date",signature="{signature}",nonce="{nonce}"'
        )
        yield request
