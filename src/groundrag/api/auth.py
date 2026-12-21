"""API key authentication and scoped authorization dependencies."""

import hmac
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from groundrag.api.deps import get_settings
from groundrag.config import Settings
from groundrag.errors import ConfigError, ForbiddenError, UnauthorizedError


@dataclass(frozen=True, slots=True)
class ApiKeyPrincipal:
    """Authenticated caller resolved from `X-API-Key` or `Authorization: Bearer`."""

    name: str
    scopes: frozenset[str]


def parse_api_keys(raw_json: str) -> dict[str, ApiKeyPrincipal]:
    """Parse `API_KEYS_JSON` mapping secret key -> {name, scopes} or list of scopes."""
    text = raw_json.strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"API_KEYS_JSON is invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError("API_KEYS_JSON must be a JSON object.")

    registry: dict[str, ApiKeyPrincipal] = {}
    for secret, meta in data.items():
        if not isinstance(secret, str) or not secret.strip():
            raise ConfigError("API_KEYS_JSON keys must be non-empty strings.")
        if isinstance(meta, list) and all(isinstance(s, str) for s in meta):
            registry[secret] = ApiKeyPrincipal(name="key", scopes=frozenset(meta))
        elif isinstance(meta, dict):
            name = str(meta.get("name", "key"))
            raw_scopes = meta.get("scopes", [])
            if not isinstance(raw_scopes, list) or not all(isinstance(s, str) for s in raw_scopes):
                raise ConfigError(f"API_KEYS_JSON scopes for '{name}' must be a list of strings.")
            registry[secret] = ApiKeyPrincipal(name=name, scopes=frozenset(raw_scopes))
        else:
            raise ConfigError(
                "API_KEYS_JSON values must be a list of scopes or {'name': ..., 'scopes': [...]}."
            )
    return registry


def extract_api_key(request: Request) -> str | None:
    """Extract bearer token or `X-API-Key` header value."""
    header_key = request.headers.get("x-api-key")
    if header_key and header_key.strip():
        return header_key.strip()
    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    return None


def _lookup_principal(token: str, registry: dict[str, ApiKeyPrincipal]) -> ApiKeyPrincipal | None:
    matched: ApiKeyPrincipal | None = None
    for secret, principal in registry.items():
        if hmac.compare_digest(token, secret):
            matched = principal
    return matched


def require_scope(scope: str) -> Callable[[Request, Settings], ApiKeyPrincipal | None]:
    """Return a FastAPI dependency enforcing `scope` when `AUTH_REQUIRED=true`."""

    def _dependency(
        request: Request,
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> ApiKeyPrincipal | None:
        if not settings.auth_required:
            return None
        registry = getattr(request.app.state, "api_keys", None)
        if not isinstance(registry, dict) or not registry:
            registry = parse_api_keys(settings.api_keys_json)
        if not registry:
            raise ConfigError("AUTH_REQUIRED is enabled but API_KEYS_JSON is empty.")
        token = extract_api_key(request)
        if token is None:
            raise UnauthorizedError("Missing API key.")
        principal = _lookup_principal(token, registry)
        if principal is None:
            raise UnauthorizedError("Invalid API key.")
        if scope not in principal.scopes and "admin" not in principal.scopes:
            raise ForbiddenError(
                f"API key '{principal.name}' lacks required scope '{scope}'.",
                code="insufficient_scope",
            )
        request.state.api_key_name = principal.name
        return principal

    return _dependency
