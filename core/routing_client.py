"""Fail-open HTTP clients for LLM-Routing LAN telemetry and optional read-only Langfuse API."""

from __future__ import annotations

import base64
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import requests

from core.routing_analytics import aggregate_raven_rubrics
from utils import validate_endpoint_url

DEFAULT_LLM_ROUTING_URL = "https://llm-routing.vendeuvre.lan"
LOCAL_MODEL_PREFIXES = ("local-", "x570-", "gx10-")


def _is_local_model(model: str | None) -> bool:
    if not model:
        return False
    bare = model.strip().lower()
    if bare.startswith("openai/"):
        bare = bare[len("openai/") :]
    return bare.startswith(LOCAL_MODEL_PREFIXES)


def _safe_int(val: Any) -> int:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return max(0, int(val))
    return 0


def _safe_float(val: Any) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return 0.0


def resolve_router_url(explicit: str | None = None) -> str:
    """Resolve the LLM-Routing base URL from explicit arg, env, or canonical HTTPS default."""
    candidate = (
        explicit or os.environ.get("LLM_ROUTING_URL") or DEFAULT_LLM_ROUTING_URL
    ).strip()
    return candidate.rstrip("/")


def fetch_dashboard_stats(
    router_url: str | None = None,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Fetch zero-auth LAN ``GET /api/dashboard-stats`` fail-open."""
    base = resolve_router_url(router_url)
    try:
        validate_endpoint_url(base, allow_private=True)
        resp = requests.get(f"{base}/api/dashboard-stats", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            return {
                "available": False,
                "error": "Unexpected non-object payload",
                "data": {},
            }
        return {"available": True, "error": None, "data": data}
    except (ValueError, requests.RequestException) as exc:
        return {"available": False, "error": str(exc), "data": {}}


def fetch_switchyard_config(
    router_url: str | None = None,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Fetch zero-auth LAN ``GET /api/dashboard/switchyard`` fail-open."""
    base = resolve_router_url(router_url)
    try:
        validate_endpoint_url(base, allow_private=True)
        resp = requests.get(f"{base}/api/dashboard/switchyard", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            return {
                "available": False,
                "error": "Unexpected non-object payload",
                "data": {},
            }
        return {"available": True, "error": None, "data": data}
    except (ValueError, requests.RequestException) as exc:
        return {"available": False, "error": str(exc), "data": {}}


def _basic_auth_headers(public_key: str, secret_key: str) -> dict[str, str]:
    token = base64.b64encode(f"{public_key}:{secret_key}".encode("utf-8")).decode(
        "ascii"
    )
    return {
        "Authorization": f"Basic {token}",
        "Accept": "application/json",
    }


def _fetch_paginated_list(
    url: str,
    headers: dict[str, str],
    params: dict[str, Any],
    *,
    max_pages: int,
    timeout: float,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    cursor: Any = None
    for _ in range(max_pages):
        page_params = dict(params)
        if cursor:
            page_params["cursor"] = cursor
        resp = requests.get(url, headers=headers, params=page_params, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict):
            break
        batch = body.get("data")
        if isinstance(batch, list):
            items.extend(row for row in batch if isinstance(row, dict))
        raw_meta = body.get("meta")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        cursor = meta.get("cursor")
        if not cursor:
            break
    return items


def fetch_langfuse_summary(
    *,
    host: str | None = None,
    public_key: str | None = None,
    secret_key: str | None = None,
    hours: int = 24,
    max_pages: int = 5,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Fetch read-only Langfuse observations, reconciled costs, and Raven/Hindsight scores."""
    lf_host = (host or os.environ.get("LANGFUSE_HOST") or "").strip().rstrip("/")
    lf_pk = (public_key or os.environ.get("LANGFUSE_READ_PUBLIC_KEY") or "").strip()
    lf_sk = (secret_key or os.environ.get("LANGFUSE_READ_SECRET_KEY") or "").strip()
    if not (lf_host and lf_pk and lf_sk):
        return {
            "available": False,
            "reason": "unconfigured",
            "error": None,
            "observations_count": 0,
            "scores_count": 0,
            "rubrics": aggregate_raven_rubrics([]),
        }

    try:
        validate_endpoint_url(lf_host, allow_private=True)
    except ValueError as exc:
        return {
            "available": False,
            "reason": "invalid_host",
            "error": str(exc),
            "observations_count": 0,
            "scores_count": 0,
            "rubrics": aggregate_raven_rubrics([]),
        }

    headers = _basic_auth_headers(lf_pk, lf_sk)
    since_iso = (datetime.now(UTC) - timedelta(hours=max(1, hours))).isoformat()

    try:
        observations = _fetch_paginated_list(
            f"{lf_host}/api/public/v2/observations",
            headers,
            {
                "fromStartTime": since_iso,
                "limit": 100,
                "type": "GENERATION",
                "fields": "core,basic,usage,model",
            },
            max_pages=max_pages,
            timeout=timeout,
        )
        scores = _fetch_paginated_list(
            f"{lf_host}/api/public/v3/scores",
            headers,
            {"fromTimestamp": since_iso, "limit": 100, "fields": "details,subject"},
            max_pages=max_pages,
            timeout=timeout,
        )
    except (requests.RequestException, ValueError) as exc:
        return {
            "available": False,
            "reason": "request_error",
            "error": str(exc),
            "observations_count": 0,
            "scores_count": 0,
            "rubrics": aggregate_raven_rubrics([]),
        }

    total_cost = 0.0
    local_calls = 0
    cloud_calls = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    by_model: dict[str, dict[str, Any]] = {}

    for obs in observations:
        model = str(obs.get("model") or "unknown")
        cost = _safe_float(obs.get("calculatedTotalCost") or obs.get("totalCost"))
        raw_usage = obs.get("usageDetails")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        p_tok = _safe_int(usage.get("input") or obs.get("inputUsage"))
        c_tok = _safe_int(
            usage.get("cache_read_input_tokens")
            or usage.get("input_cached_tokens")
            or usage.get("cached_tokens")
        )
        o_tok = _safe_int(usage.get("output") or obs.get("outputUsage"))

        total_cost += cost
        prompt_tokens += p_tok
        cached_tokens += c_tok
        completion_tokens += o_tok
        if _is_local_model(model):
            local_calls += 1
        else:
            cloud_calls += 1

        bucket = by_model.setdefault(
            model,
            {
                "model": model,
                "calls": 0,
                "cost_usd": 0.0,
                "prompt_tokens": 0,
                "cached_tokens": 0,
            },
        )
        bucket["calls"] += 1
        bucket["cost_usd"] = round(bucket["cost_usd"] + cost, 6)
        bucket["prompt_tokens"] += p_tok
        bucket["cached_tokens"] += c_tok

    total_calls = local_calls + cloud_calls
    local_pct = round((local_calls / total_calls) * 100.0, 1) if total_calls else 0.0
    cache_pct = (
        round((min(cached_tokens, prompt_tokens) / prompt_tokens) * 100.0, 1)
        if prompt_tokens > 0
        else 0.0
    )

    return {
        "available": True,
        "reason": "ok",
        "error": None,
        "window_hours": hours,
        "observations_count": len(observations),
        "scores_count": len(scores),
        "total_cost_usd": round(total_cost, 6),
        "local_calls": local_calls,
        "cloud_calls": cloud_calls,
        "local_offload_pct": local_pct,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "cache_hit_pct": cache_pct,
        "by_model": sorted(
            by_model.values(), key=lambda r: (-r["cost_usd"], -r["calls"])
        ),
        "rubrics": aggregate_raven_rubrics(scores),
    }
