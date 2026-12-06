"""API key authentication dependency behind an extensible AuthProvider interface."""

import hmac

from fastapi import Depends, Security
from fastapi.security import APIKeyHeader

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    provided_key: str | None = Security(_api_key_header),
    settings: Settings = Depends(get_settings),
) -> str:
    """Validate X-API-Key header using constant-time comparison."""
    if not provided_key or not hmac.compare_digest(provided_key, settings.api_key):
        raise AuthenticationError("Invalid or missing API key.")
    return provided_key
