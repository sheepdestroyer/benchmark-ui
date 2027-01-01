"""Fail-open HTTP clients for LLM-Routing LAN telemetry and optional read-only Langfuse API."""

from __future__ import annotations

import base64
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import requests

from core.routing_analytics import (
    RAVEN_CATEGORICAL_RUBRICS,
    RAVEN_NUMERIC_RUBRICS,
    aggregate_raven_rubrics,
)
from utils import validate_endpoint_url

DEFAULT_LLM_ROUTING_URL = "https://llm-routing.vendeuvre.lan"
LOCAL_MODEL_PREFIXES = ("local-", "x570-", "gx10-")
OPENROUTER_BILLED_COST_SCORE = "openrouter_billed_cost_usd"
AGGREGATE_KPI_TRACE_ID = "router-aggregate-kpis"
LANGFUSE_TRACKED_SCORE_NAMES: tuple[str, ...] = (
    *RAVEN_NUMERIC_RUBRICS,
    *RAVEN_CATEGORICAL_RUBRICS,
    OPENROUTER_BILLED_COST_SCORE,
)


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


def _parse_iso_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _extract_score_trace_id(score: dict[str, Any]) -> str:
    direct = score.get("traceId")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    raw_subject = score.get("subject")
    if isinstance(raw_subject, dict):
        subj_id = raw_subject.get("id")
        if isinstance(subj_id, str) and subj_id.strip():
            return subj_id.strip()
    return ""


def _is_litellm_observation(obs: dict[str, Any]) -> bool:
    if str(obs.get("name") or "") == "litellm_request":
        return True
    raw_meta = obs.get("metadata")
    if isinstance(raw_meta, dict):
        if raw_meta.get("scope.name") == "litellm":
            return True
        if raw_meta.get("resourceAttributes.service.name") == "litellm":
            return True
    return False


def _observation_usage(obs: dict[str, Any]) -> tuple[int, int, int]:
    """Return ``(uncached_prompt_tokens, cached_tokens, completion_tokens)``."""
    raw_usage = obs.get("usageDetails")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    uncached_in = _safe_int(usage.get("input") or obs.get("inputUsage")) + _safe_int(
        usage.get("cache_creation_input_tokens")
    )
    cached_in = _safe_int(
        usage.get("cache_read_input_tokens")
        or usage.get("input_cached_tokens")
        or usage.get("cached_tokens")
    )
    out_tok = _safe_int(usage.get("output") or obs.get("outputUsage"))
    return uncached_in, cached_in, out_tok


def _deduplicate_observations(
    observations: list[dict[str, Any]],
    *,
    max_skew_seconds: float = 5.0,
) -> tuple[list[dict[str, Any]], int]:
    """Drop client-side (e.g. Hermes ``LLM call``) duplicates of ``litellm`` spans."""
    litellm_entries: list[
        tuple[str, str, int, int, datetime | None, dict[str, Any]]
    ] = []
    client_entries: list[dict[str, Any]] = []

    for obs in observations:
        if _is_litellm_observation(obs):
            model = str(obs.get("model") or "unknown")
            trace_id = str(obs.get("traceId") or "")
            p_tok, c_tok, o_tok = _observation_usage(obs)
            litellm_entries.append(
                (
                    trace_id,
                    model,
                    p_tok + c_tok,
                    o_tok,
                    _parse_iso_timestamp(obs.get("startTime")),
                    obs,
                )
            )
        else:
            client_entries.append(obs)

    used_litellm: set[int] = set()
    kept_clients: list[dict[str, Any]] = []
    dropped = 0

    for obs in client_entries:
        model = str(obs.get("model") or "unknown")
        trace_id = str(obs.get("traceId") or "")
        p_tok, c_tok, o_tok = _observation_usage(obs)
        total_prompt = p_tok + c_tok
        start_dt = _parse_iso_timestamp(obs.get("startTime"))

        matched_idx: int | None = None
        for idx, (l_tid, l_model, l_prompt, l_out, l_dt, _) in enumerate(
            litellm_entries
        ):
            if idx in used_litellm or l_model != model:
                continue
            same_trace = bool(trace_id and l_tid and trace_id == l_tid)
            same_turn = (
                l_prompt == total_prompt
                and l_out == o_tok
                and start_dt is not None
                and l_dt is not None
                and abs((l_dt - start_dt).total_seconds()) <= max_skew_seconds
            )
            if same_trace or same_turn:
                matched_idx = idx
                break

        if matched_idx is not None:
            used_litellm.add(matched_idx)
            dropped += 1
        else:
            kept_clients.append(obs)

    deduped = [entry[5] for entry in litellm_entries] + kept_clients
    return deduped, dropped


def _filter_scores(
    scores: list[dict[str, Any]],
    *,
    max_timestamp: datetime,
) -> list[dict[str, Any]]:
    """Exclude ``router-aggregate-kpis`` and far-future (e.g. ``9999-12-31``) score rows."""
    seen_ids: set[str] = set()
    filtered: list[dict[str, Any]] = []
    for row in scores:
        trace_id = _extract_score_trace_id(row)
        if trace_id == AGGREGATE_KPI_TRACE_ID:
            continue
        ts = _parse_iso_timestamp(row.get("timestamp"))
        if ts is not None and ts > max_timestamp:
            continue
        score_id = row.get("id")
        if isinstance(score_id, str) and score_id:
            if score_id in seen_ids:
                continue
            seen_ids.add(score_id)
        filtered.append(row)
    return filtered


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
    now = datetime.now(UTC)
    since_iso = (now - timedelta(hours=max(1, hours))).isoformat()
    until_dt = now + timedelta(days=1)
    until_iso = until_dt.isoformat()

    try:
        raw_observations = _fetch_paginated_list(
            f"{lf_host}/api/public/v2/observations",
            headers,
            {
                "fromStartTime": since_iso,
                "limit": 100,
                "type": "GENERATION",
                "fields": "core,basic,usage,model,metadata",
            },
            max_pages=max_pages,
            timeout=timeout,
        )
        raw_scores: list[dict[str, Any]] = []
        for score_name in LANGFUSE_TRACKED_SCORE_NAMES:
            raw_scores.extend(
                _fetch_paginated_list(
                    f"{lf_host}/api/public/v3/scores",
                    headers,
                    {
                        "name": score_name,
                        "fromTimestamp": since_iso,
                        "toTimestamp": until_iso,
                        "limit": 100,
                        "fields": "details,subject",
                    },
                    max_pages=max_pages,
                    timeout=timeout,
                )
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

    observations, deduplicated_count = _deduplicate_observations(raw_observations)
    scores = _filter_scores(raw_scores, max_timestamp=until_dt)

    total_cost = 0.0
    local_calls = 0
    cloud_calls = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    by_model: dict[str, dict[str, Any]] = {}
    obs_cost_by_trace: dict[str, float] = {}
    obs_model_by_trace: dict[str, str] = {}

    for obs in observations:
        model = str(obs.get("model") or "unknown")
        cost = _safe_float(obs.get("calculatedTotalCost") or obs.get("totalCost"))
        p_tok, c_tok, o_tok = _observation_usage(obs)
        trace_id = str(obs.get("traceId") or "")
        if trace_id:
            obs_cost_by_trace[trace_id] = obs_cost_by_trace.get(trace_id, 0.0) + cost
            obs_model_by_trace[trace_id] = model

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

    # Fold authoritative OpenRouter billed cost scores when observation cost is $0.00
    for score in scores:
        if score.get("name") != OPENROUTER_BILLED_COST_SCORE:
            continue
        billed = _safe_float(score.get("value"))
        if billed <= 0.0:
            continue
        trace_id = _extract_score_trace_id(score)
        if trace_id and obs_cost_by_trace.get(trace_id, 0.0) > 0.0:
            continue
        raw_meta = score.get("metadata")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        model_key = str(
            meta.get("requested_model")
            or meta.get("openrouter_served_model")
            or obs_model_by_trace.get(trace_id, "")
            or "openrouter-auto"
        )
        total_cost += billed
        bucket = by_model.setdefault(
            model_key,
            {
                "model": model_key,
                "calls": 0,
                "cost_usd": 0.0,
                "prompt_tokens": 0,
                "cached_tokens": 0,
            },
        )
        bucket["cost_usd"] = round(bucket["cost_usd"] + billed, 6)

    total_calls = local_calls + cloud_calls
    local_pct = round((local_calls / total_calls) * 100.0, 1) if total_calls else 0.0
    total_input = prompt_tokens + cached_tokens
    cache_pct = (
        round((cached_tokens / total_input) * 100.0, 1) if total_input > 0 else 0.0
    )

    return {
        "available": True,
        "reason": "ok",
        "error": None,
        "window_hours": hours,
        "observations_count": len(observations),
        "deduplicated_count": deduplicated_count,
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
