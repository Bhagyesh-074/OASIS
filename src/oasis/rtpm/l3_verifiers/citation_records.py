"""Offline DOI and URL resolution from trusted, pre-recorded HTTP responses."""

from __future__ import annotations

import hashlib
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DOI = re.compile(r"(?:doi:\s*|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s<>\"?#]+)", re.IGNORECASE)


def canonical_reference(value: str) -> str:
    """Match DOI aliases and HTTP origins without folding case-sensitive URL paths."""
    value = value.strip()
    if not value or len(value) > 2048 or any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError("Invalid external citation")
    doi = DOI.fullmatch(value)
    if doi:
        return "doi:" + doi[1].casefold()
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise ValueError("Expected a DOI or HTTP(S) URL without credentials")
    if parts.port is not None and not 1 <= parts.port <= 65535:
        raise ValueError("Invalid URL port")
    if "\\" in value or parts.hostname in ("doi.org", "dx.doi.org"):
        raise ValueError("Invalid URL or DOI")
    return parts._replace(netloc=parts.netloc.lower(), path=parts.path or "/", fragment="").geturl()


class RecordedResponse(BaseModel):
    """The evidence needed for offline resolution, excluding headers and response text."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    identifier: str
    status_code: int | None = Field(ge=100, le=599)
    body_sha256: str | None = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("identifier")
    @classmethod
    def normalize_identifier(cls, value: str) -> str:
        return canonical_reference(value)

    @model_validator(mode="after")
    def verify_capture(self) -> RecordedResponse:
        if (self.status_code is None) != (self.body_sha256 is None):
            raise ValueError("A recorded HTTP response requires a body digest")
        return self

    @property
    def resolution(self) -> Literal["resolved", "not_found", "unreachable"]:
        if self.status_code in (404, 410):
            return "not_found"
        if self.status_code is not None and 200 <= self.status_code < 300:
            return "resolved"
        return "unreachable"


def capture_response(identifier: str, status_code: int | None, body: bytes = b"") -> RecordedResponse:
    """Capture an approved response once. A transport failure has no HTTP status."""
    if status_code is None and body:
        raise ValueError("An unreachable endpoint cannot have a response body")
    return RecordedResponse(
        identifier=identifier, status_code=status_code,
        body_sha256=hashlib.sha256(body).hexdigest() if status_code is not None else None,
    )
