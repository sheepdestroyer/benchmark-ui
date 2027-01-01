#!/usr/bin/env python3
"""Spillover threshold concurrency sweep benchmark for StickyQfnRouter local pools.

Measures makespan wall time, p50/p95 TTFT, aggregate tok/s, per-host call split,
and KV cache hit % across ``thresholds`` x ``concurrencies`` against ``local-llm``
(optionally toggling ``/api/dashboard/local-pool/spillover`` when an admin URL is
provided) and emits a ``routing-snapshot-v2`` (``kind: "spillover_sweep"``) JSON.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import requests

from eval_candidate import make_filler_prompt
from utils import auth_headers, validate_endpoint_url

SPILLOVER_SCHEMA_VERSION = "routing-snapshot-v2"
SPILLOVER_SNAPSHOT_KIND = "spillover_sweep"
DEFAULT_THRESHOLDS = (1, 2, 3, 4, 8)
DEFAULT_CONCURRENCIES = (1, 2, 4, 6, 8)
DEFAULT_ENDPOINT = "https://llm-routing.vendeuvre.lan"
DEFAULT_MODEL = "local-llm"


def parse_int_list(raw: str, *, name: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"{name} must contain at least one positive integer")
    values: list[int] = []
    for item in items:
        try:
            num = int(item)
        except ValueError as exc:
            raise ValueError(f"Invalid integer '{item}' in {name}") from exc
        if num <= 0:
            raise ValueError(f"{name} values must be > 0, got {num}")
        values.append(num)
    return values


def percentile(values: list[float], pct: float) -> float | None:
    """Compute nearest-rank percentile in [0, 100] over non-empty float list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return round(ordered[min(rank - 1, len(ordered) - 1)], 4)


_GENERIC_POOL_LABELS: frozenset[str] = frozenset(
    {
        "local-llm",
        "local-llm-vl",
        "local-llm-hass",
        "route/auto",
        "route/lan-auto",
        "route/stage-coding",
        "route/plan-execute",
        "unknown",
    }
)


def _normalize_host_or_label(raw: str) -> str:
    val = raw.strip().lower()
    if not val:
        return ""
    if val.startswith("openai/"):
        val = val[len("openai/") :]
    if "x570" in val or "glimmer" in val or "llamampere" in val:
        return "x570"
    if "gx10" in val or "basalt" in val or "mistral" in val:
        return "gx10"
    if val in _GENERIC_POOL_LABELS:
        return ""
    return val


def detect_served_host(headers: dict[str, str], payload_model: str | None) -> str:
    """Infer serving host/label, strictly prioritizing ``x-local-pool-host``."""
    lower_headers = {k.lower(): v.strip() for k, v in headers.items() if v}

    for candidate in (
        lower_headers.get("x-local-pool-host", ""),
        lower_headers.get("x-served-by", ""),
        lower_headers.get("x-upstream-host", ""),
        lower_headers.get("x-switchyard-model", ""),
        payload_model or "",
    ):
        normalized = _normalize_host_or_label(candidate)
        if normalized:
            return normalized

    return "unknown"


def stream_spillover_request(
    endpoint: str,
    payload: dict[str, Any],
    *,
    timeout: float = 180.0,
    api_key: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Execute one streaming chat completion and capture TTFT, usage, and host split."""
    url = f"{endpoint.rstrip('/')}/v1/chat/completions"
    body = dict(payload)
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    headers = auth_headers(api_key)
    headers["Accept"] = "text/event-stream"
    if session_id:
        headers["x-session-id"] = session_id

    t0 = time.perf_counter()
    ttft: float | None = None
    usage: dict[str, Any] = {}
    served_model: str | None = None
    resp_headers: dict[str, str] = {}
    chunks = 0

    try:
        with requests.post(
            url, headers=headers, json=body, stream=True, timeout=timeout
        ) as resp:
            resp_headers = dict(resp.headers)
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if isinstance(ev.get("model"), str) and ev["model"]:
                    served_model = ev["model"]
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                    ):
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        chunks += 1
    except requests.RequestException as exc:
        return {
            "ok": False,
            "error": str(exc),
            "wall_s": round(time.perf_counter() - t0, 4),
            "host": detect_served_host(resp_headers, served_model),
        }

    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or chunks)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    return {
        "ok": True,
        "ttft_s": round(ttft, 4),
        "wall_s": round(wall, 4),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "host": detect_served_host(resp_headers, served_model),
        "served_model": served_model,
    }


def get_spillover_threshold(
    admin_url: str,
    *,
    admin_token: str | None = None,
    timeout: float = 10.0,
) -> int | None:
    """Query the current live spillover threshold from the router admin API."""
    validate_endpoint_url(admin_url, allow_private=True)
    url = f"{admin_url.rstrip('/')}/api/dashboard/local-pool/spillover"
    try:
        resp = requests.get(url, headers=auth_headers(admin_token), timeout=timeout)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not isinstance(data, dict):
            return None
        val = data.get("primary_max_slots") or data.get("spillover_threshold")
        return int(val) if isinstance(val, int) and not isinstance(val, bool) else None
    except requests.RequestException, ValueError:
        return None


def set_spillover_threshold(
    admin_url: str,
    threshold: int,
    *,
    admin_token: str | None = None,
    timeout: float = 10.0,
) -> bool:
    """Update the live spillover threshold via ``POST /api/dashboard/local-pool/spillover``."""
    validate_endpoint_url(admin_url, allow_private=True)
    url = f"{admin_url.rstrip('/')}/api/dashboard/local-pool/spillover"
    try:
        resp = requests.post(
            url,
            headers=auth_headers(admin_token),
            json={"primary_max_slots": int(threshold)},
            timeout=timeout,
        )
        return resp.status_code == 200
    except requests.RequestException:
        return False


def run_concurrency_cell(
    endpoint: str,
    model: str,
    *,
    threshold: int,
    concurrency: int,
    prompt_tokens: int = 4000,
    max_tokens: int = 128,
    shared_prefix: bool = False,
    timeout: float = 180.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run one ``(threshold, concurrency)`` batch and aggregate latency/throughput/host metrics."""
    salt_base = f"spill-t{threshold}-c{concurrency}-{int(time.time())}"
    if shared_prefix:
        prefix = make_filler_prompt(prompt_tokens, f"{salt_base}-shared")
        prompts = [
            f"{prefix}\nSubagent request #{idx + 1}." for idx in range(concurrency)
        ]
    else:
        prompts = [
            make_filler_prompt(prompt_tokens, f"{salt_base}-{idx}")
            for idx in range(concurrency)
        ]

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(
                stream_spillover_request,
                endpoint,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                },
                timeout=timeout,
                api_key=api_key,
                session_id=f"{salt_base}-w{idx}",
            )
            for idx, prompt in enumerate(prompts)
        ]
        outcomes = [f.result() for f in futures]
    makespan = round(time.perf_counter() - t_start, 4)

    ok_items = [o for o in outcomes if o.get("ok")]
    ttfts = [float(o["ttft_s"]) for o in ok_items]
    total_prompt = sum(int(o.get("prompt_tokens") or 0) for o in ok_items)
    total_cached = sum(int(o.get("cached_tokens") or 0) for o in ok_items)
    total_comp = sum(int(o.get("completion_tokens") or 0) for o in ok_items)
    host_split: dict[str, int] = {}
    for item in outcomes:
        host = str(item.get("host") or "unknown")
        host_split[host] = host_split.get(host, 0) + 1

    kv_cache_hit_pct = (
        round((total_cached / total_prompt) * 100.0, 2) if total_prompt > 0 else 0.0
    )
    agg_tok_s = round(total_comp / max(makespan, 1e-4), 2)
    mean_ttft = round(sum(ttfts) / len(ttfts), 4) if ttfts else None

    return {
        "threshold": threshold,
        "concurrency": concurrency,
        "requests": concurrency,
        "ok": len(ok_items),
        "errors": concurrency - len(ok_items),
        "makespan_s": makespan,
        "mean_ttft_s": mean_ttft,
        "p50_ttft_s": percentile(ttfts, 50.0),
        "p95_ttft_s": percentile(ttfts, 95.0),
        "aggregate_tok_s": agg_tok_s,
        "prompt_tokens": total_prompt,
        "cached_tokens": total_cached,
        "completion_tokens": total_comp,
        "kv_cache_hit_pct": kv_cache_hit_pct,
        "host_split": dict(sorted(host_split.items())),
    }


def recommend_threshold(results: list[dict[str, Any]]) -> int | None:
    """Pick the threshold minimizing total makespan among error-free sweeps."""
    by_threshold: dict[int, list[dict[str, Any]]] = {}
    for row in results:
        by_threshold.setdefault(int(row["threshold"]), []).append(row)

    candidates: list[tuple[float, float, int]] = []
    for threshold, rows in by_threshold.items():
        if any(int(r.get("errors") or 0) > 0 for r in rows):
            continue
        total_makespan = sum(float(r.get("makespan_s") or 0.0) for r in rows)
        mean_tps = sum(float(r.get("aggregate_tok_s") or 0.0) for r in rows) / len(rows)
        candidates.append((round(total_makespan, 4), -round(mean_tps, 4), threshold))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def run_spillover_sweep(
    endpoint: str,
    model: str = DEFAULT_MODEL,
    *,
    thresholds: list[int] | None = None,
    concurrencies: list[int] | None = None,
    prompt_tokens: int = 4000,
    max_tokens: int = 128,
    shared_prefix: bool = False,
    timeout: float = 180.0,
    api_key: str | None = None,
    admin_url: str | None = None,
    admin_token: str | None = None,
) -> dict[str, Any]:
    """Run the full threshold x concurrency spillover efficiency sweep."""
    clean_endpoint = validate_endpoint_url(endpoint, allow_private=True)
    thresh_list = list(thresholds if thresholds is not None else DEFAULT_THRESHOLDS)
    conc_list = list(
        concurrencies if concurrencies is not None else DEFAULT_CONCURRENCIES
    )

    mode = "fixed"
    original_threshold: int | None = None
    if admin_url:
        validate_endpoint_url(admin_url, allow_private=True)
        original_threshold = get_spillover_threshold(admin_url, admin_token=admin_token)

    results: list[dict[str, Any]] = []
    try:
        for threshold in thresh_list:
            if admin_url:
                toggled = set_spillover_threshold(
                    admin_url, threshold, admin_token=admin_token
                )
                if toggled:
                    mode = "toggled"
            for conc in conc_list:
                results.append(
                    run_concurrency_cell(
                        clean_endpoint,
                        model,
                        threshold=threshold,
                        concurrency=conc,
                        prompt_tokens=prompt_tokens,
                        max_tokens=max_tokens,
                        shared_prefix=shared_prefix,
                        timeout=timeout,
                        api_key=api_key,
                    )
                )
    finally:
        if admin_url and original_threshold is not None:
            set_spillover_threshold(
                admin_url, original_threshold, admin_token=admin_token
            )

    return {
        "schema_version": SPILLOVER_SCHEMA_VERSION,
        "kind": SPILLOVER_SNAPSHOT_KIND,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "endpoint": clean_endpoint,
        "model": model,
        "mode": mode,
        "thresholds": thresh_list,
        "concurrencies": conc_list,
        "prompt_tokens_target": prompt_tokens,
        "max_tokens": max_tokens,
        "shared_prefix": shared_prefix,
        "results": results,
        "recommended_threshold": recommend_threshold(results),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for spillover threshold sweeps."""
    parser = argparse.ArgumentParser(
        description="Benchmark StickyQfnRouter spillover threshold efficiency across concurrency levels."
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--thresholds",
        default=",".join(str(t) for t in DEFAULT_THRESHOLDS),
        help="Comma-separated primary_max_slots thresholds (default: 1,2,3,4,8)",
    )
    parser.add_argument(
        "--concurrencies",
        default=",".join(str(c) for c in DEFAULT_CONCURRENCIES),
        help="Comma-separated concurrency levels (default: 1,2,4,6,8)",
    )
    parser.add_argument("--prompt-tokens", type=int, default=4000)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--shared-prefix",
        action="store_true",
        help="Share a common prompt prefix across concurrent workers to test KV cache reuse",
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--admin-url",
        default=None,
        help="Optional router base URL exposing /api/dashboard/local-pool/spillover",
    )
    parser.add_argument("--admin-token", default=None)
    parser.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    thresholds = parse_int_list(args.thresholds, name="thresholds")
    concurrencies = parse_int_list(args.concurrencies, name="concurrencies")
    api_key = (
        args.api_key
        or os.environ.get("API_KEY")
        or os.environ.get("ROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )
    admin_token = args.admin_token or os.environ.get("ROUTER_ADMIN_TOKEN") or api_key
    payload = run_spillover_sweep(
        args.endpoint,
        args.model,
        thresholds=thresholds,
        concurrencies=concurrencies,
        prompt_tokens=args.prompt_tokens,
        max_tokens=args.max_tokens,
        shared_prefix=args.shared_prefix,
        timeout=args.timeout,
        api_key=api_key,
        admin_url=args.admin_url,
        admin_token=admin_token,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(
        f"Wrote spillover sweep ({len(payload['results'])} cells, mode={payload['mode']}, "
        f"recommended={payload['recommended_threshold']}) to {out_path}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
