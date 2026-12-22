"""SSRF-guarded endpoint registry CRUD (0600) and live ``/v1/models`` probing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

from core.storage import atomic_write_json
from utils import auth_headers, validate_endpoint_url

DEFAULT_ENDPOINTS: tuple[dict[str, str], ...] = (
    {
        "name": "x570-llm",
        "url": "https://x570-llm.vendeuvre.lan",
        "api_key": "",
    },
    {
        "name": "gx10-llm",
        "url": "https://gx10-llm.vendeuvre.lan",
        "api_key": "",
    },
    {
        "name": "LLM-Routing",
        "url": "https://llm-routing.vendeuvre.lan",
        "api_key": "",
    },
    {
        "name": "llama-router",
        "url": "https://llama.vendeuvre.lan",
        "api_key": "",
    },
)


def default_endpoints() -> list[dict[str, str]]:
    """Return fresh mutable copies of the canonical HTTPS LAN endpoint defaults."""
    return [dict(item) for item in DEFAULT_ENDPOINTS]


def load_endpoints(path: Path) -> list[dict[str, str]]:
    """Load saved endpoints from ``endpoints.json``, falling back to canonical defaults."""
    if not path.is_file():
        return default_endpoints()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return default_endpoints()
    if not isinstance(raw, list):
        return default_endpoints()

    cleaned: list[dict[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        url = str(entry.get("url") or "").strip().rstrip("/")
        api_key = str(entry.get("api_key") or "")
        if name and url:
            cleaned.append({"name": name, "url": url, "api_key": api_key})
    return cleaned if cleaned else default_endpoints()


def save_endpoints(path: Path, endpoints: list[dict[str, str]]) -> Path:
    """Validate all endpoint URLs (SSRF-guarded, LAN allowed) and write atomically with ``0600``."""
    sanitized: list[dict[str, str]] = []
    for entry in endpoints:
        name = str(entry.get("name") or "").strip()
        if not name:
            raise ValueError("Endpoint name cannot be empty.")
        url = validate_endpoint_url(
            str(entry.get("url") or "").strip(), allow_private=True
        ).rstrip("/")
        sanitized.append(
            {
                "name": name,
                "url": url,
                "api_key": str(entry.get("api_key") or "").strip(),
            }
        )
    return atomic_write_json(path, sanitized, mode=0o600)


def upsert_endpoint(
    path: Path, name: str, url: str, api_key: str = ""
) -> list[dict[str, str]]:
    """Insert or update an endpoint by name and persist to ``endpoints.json``."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Endpoint name cannot be empty.")
    clean_url = validate_endpoint_url(url, allow_private=True).rstrip("/")
    items = load_endpoints(path)
    updated = False
    for item in items:
        if item["name"] == clean_name:
            item["url"] = clean_url
            item["api_key"] = api_key.strip()
            updated = True
            break
    if not updated:
        items.append({"name": clean_name, "url": clean_url, "api_key": api_key.strip()})
    save_endpoints(path, items)
    return items


def delete_endpoint(path: Path, name: str) -> list[dict[str, str]]:
    """Remove an endpoint by name and persist the remaining registry."""
    items = [ep for ep in load_endpoints(path) if ep["name"] != name]
    save_endpoints(path, items)
    return items


def probe_endpoint_models(
    url: str,
    api_key: str | None = None,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Probe ``GET <url>/v1/models`` and return online status + available model IDs."""
    try:
        clean_url = validate_endpoint_url(url, allow_private=True).rstrip("/")
    except ValueError as exc:
        return {"online": False, "models": [], "error": str(exc)}

    try:
        resp = requests.get(
            f"{clean_url}/v1/models",
            headers=auth_headers(api_key),
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        return {"online": False, "models": [], "error": str(exc)}

    raw_data = payload.get("data") if isinstance(payload, dict) else None
    models: list[str] = []
    if isinstance(raw_data, list):
        for item in raw_data:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
    return {"online": True, "models": models, "error": None}
