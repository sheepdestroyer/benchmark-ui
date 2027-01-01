"""Deployment provenance tuple capture and engine inspection utilities."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from utils import validate_endpoint_url

ENGINE_CANONICAL_NAMES: dict[str, str] = {
    "glimmer-turbo": "glimmer-turbo",
    "glimmer_turbo": "glimmer-turbo",
    "llamampere": "llamAmpere",
    "llam-ampere": "llamAmpere",
}


@dataclass
class DeploymentTuple:
    """Canonical description of an evaluated engine/model deployment."""

    engine: str = "unknown"
    engine_version: str = ""
    model_alias: str = ""
    weight_quant: str = "Unknown"
    kv_quant: str = "Unknown"
    kv_type: str = ""
    routing_mode: str = "unknown"
    speculative_mode: str = "none"
    thinking_default: bool | None = None
    parallel_slots: int | None = None
    max_context: int | None = None
    split_mode: str = ""
    tensor_parallel: int | None = None
    data_parallel: int | None = None
    gpu_count: int | None = None
    nvlink: bool | None = None
    host: str = ""
    hardware_profile: str = ""
    launch_env: dict[str, str] = field(default_factory=dict)
    extra_meta: dict[str, Any] = field(default_factory=dict)


def parse_extra_meta(raw: str | None) -> dict[str, Any]:
    """Parse ``--extra-meta`` JSON inline string or ``@file.json`` reference."""
    if not raw or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("@"):
        path = Path(text[1:]).expanduser()
        text = path.read_text(encoding="utf-8")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("extra_meta must decode to a JSON object")
    return parsed


def _auth_headers(api_key: str | None = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    return headers


def _probe_json(
    url: str,
    headers: dict[str, str],
    timeout: float = 5.0,
) -> dict[str, Any] | None:
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None
    except requests.RequestException, ValueError:
        return None


def _infer_host_profile(endpoint: str) -> tuple[str, str]:
    parsed = urlparse(endpoint)
    host = parsed.hostname or "unknown"
    if host in {
        "127.0.0.1",
        "localhost",
        "::1",
        "x570-llm.vendeuvre.lan",
        "x570-llm.x570.vendeuvre.lan",
        "llama.vendeuvre.lan",
        "llama.x570.vendeuvre.lan",
        "llama.dev.vendeuvre.lan",
    }:
        return "x570", "Dual RTX 3090 48GB NVLink + Ryzen 9 5950X"
    if host in {"192.168.0.31", "gx10-llm.vendeuvre.lan"}:
        return "gx10", "DGX Spark / Asus Ascend GX10 GB10 sm_121"
    return host, f"remote:{host}"


def _infer_quant_from_strings(*values: str) -> str:
    joined = " ".join(v for v in values if v)
    patterns = (
        r"(NVFP4-DQ8|NVFP4-QAD|NVFP4|FP4-Local|SQ-\d+|UD-Q[0-9]+_K_[A-Z]+|"
        r"UD-IQ[0-9]+_[A-Z]+|IQ[0-9]+_[A-Z]+|Q[0-9]+_K_[A-Z]+|Q[0-9]+_[0-9]+|BF16)"
    )
    match = re.search(patterns, joined, re.IGNORECASE)
    return match.group(1) if match else "Unknown"


def _normalize_engine_name(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""
    return ENGINE_CANONICAL_NAMES.get(cleaned, cleaned)


def _opt_pos_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed > 0 else None
    return None


def _extract_cli_arg(args: list[Any], flags: tuple[str, ...]) -> str:
    for idx, token in enumerate(args):
        if token in flags and idx + 1 < len(args):
            return str(args[idx + 1])
    return ""


def _detect_engine_name(
    *,
    health: dict[str, Any] | None,
    model_entry: dict[str, Any],
    props: dict[str, Any] | None,
    host: str,
) -> str:
    owned_by = str(model_entry.get("owned_by") or "").lower()
    hint_parts = [owned_by]
    if health:
        for key in ("engine", "backend", "server", "version", "build"):
            val = health.get(key)
            if isinstance(val, str) and val:
                hint_parts.append(val.lower())
    if props:
        for key in ("build_info", "engine", "backend"):
            val = props.get(key)
            if isinstance(val, str) and val:
                hint_parts.append(val.lower())
    hints = " ".join(hint_parts)

    if "glimmer-turbo" in hints or "glimmer_turbo" in hints:
        return "glimmer-turbo"
    if "llamampere" in hints or "llam-ampere" in hints:
        return "llamAmpere"
    if health and ("max_context" in health or "loaded" in health):
        return "basalt" if "basalt" in owned_by or host == "gx10" else "strata"
    if props or "status" in model_entry or "llamacpp" in owned_by:
        return "llama.cpp"
    if "strata" in owned_by:
        return "strata"
    return "unknown"


def detect_engine_from_endpoint(
    endpoint: str,
    model_alias: str,
    *,
    engine_override: str | None = None,
    api_key: str | None = None,
    health_payload: dict[str, Any] | None = None,
    models_payload: dict[str, Any] | None = None,
    props_payload: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> DeploymentTuple:
    """Inspect OpenAI-compatible server metadata and assemble a DeploymentTuple."""
    validate_endpoint_url(endpoint, allow_private=True)
    base = endpoint.rstrip("/")
    headers = _auth_headers(api_key)

    health = (
        health_payload
        if health_payload is not None
        else _probe_json(f"{base}/health", headers)
    )
    models = (
        models_payload
        if models_payload is not None
        else _probe_json(f"{base}/v1/models", headers)
    )
    props = (
        props_payload
        if props_payload is not None
        else _probe_json(f"{base}/props", headers)
    )

    meta = dict(extra_meta or {})
    host, hw_profile = _infer_host_profile(base)

    engine = _normalize_engine_name(str(engine_override or meta.get("engine") or ""))
    engine_version = str(meta.get("engine_version") or "")
    kv_quant = str(meta.get("kv_quant") or "Unknown")
    kv_type = str(meta.get("kv_type") or "")
    weight_quant = str(meta.get("weight_quant") or "Unknown")
    routing_mode = str(meta.get("routing_mode") or "unknown")
    spec_mode = str(meta.get("speculative_mode") or "none")
    parallel_slots = meta.get("parallel_slots")
    max_context = meta.get("max_context")
    thinking_default = meta.get("thinking_default")
    split_mode = str(meta.get("split_mode") or "")
    tensor_parallel = _opt_pos_int(meta.get("tensor_parallel"))
    data_parallel = _opt_pos_int(meta.get("data_parallel"))
    gpu_count = _opt_pos_int(meta.get("gpu_count"))
    raw_nvlink = meta.get("nvlink")
    nvlink: bool | None = raw_nvlink if isinstance(raw_nvlink, bool) else None

    model_entry: dict[str, Any] = {}
    if models and isinstance(models.get("data"), list):
        for item in models["data"]:
            if isinstance(item, dict) and item.get("id") == model_alias:
                model_entry = item
                break
        if not model_entry and models["data"]:
            first = models["data"][0]
            if isinstance(first, dict):
                model_entry = first

    if not engine:
        engine = _detect_engine_name(
            health=health,
            model_entry=model_entry,
            props=props,
            host=host,
        )

    if not engine_version and health:
        engine_version = str(
            health.get("version") or health.get("build") or engine_version
        )
    if max_context is None and health and isinstance(health.get("max_context"), int):
        max_context = health["max_context"]
    if (
        max_context is None
        and props
        and isinstance(props.get("default_generation_settings"), dict)
    ):
        n_ctx = props["default_generation_settings"].get("n_ctx")
        if isinstance(n_ctx, int):
            max_context = n_ctx
    if parallel_slots is None and props and isinstance(props.get("total_slots"), int):
        parallel_slots = props["total_slots"]
    if parallel_slots is None and health and isinstance(health.get("parallel"), int):
        parallel_slots = health["parallel"]

    raw_status = model_entry.get("status")
    status_args: list[Any] = (
        raw_status.get("args") or [] if isinstance(raw_status, dict) else []
    )

    if kv_quant == "Unknown" and health and isinstance(health.get("kv"), str):
        kv_quant = health["kv"]
    if kv_quant == "Unknown" and status_args:
        found_kv = _extract_cli_arg(status_args, ("-ctk", "--cache-type-k"))
        if found_kv:
            kv_quant = found_kv

    if not kv_type and health and isinstance(health.get("kv_type"), str):
        kv_type = health["kv_type"]
    if not kv_type and kv_quant != "Unknown":
        kv_type = kv_quant
    elif kv_type and kv_quant == "Unknown":
        kv_quant = kv_type

    if not split_mode and health and isinstance(health.get("split_mode"), str):
        split_mode = health["split_mode"]
    if not split_mode and status_args:
        split_mode = _extract_cli_arg(status_args, ("-sm", "--split-mode"))

    if tensor_parallel is None and health:
        tensor_parallel = _opt_pos_int(health.get("tensor_parallel"))
    if tensor_parallel is None and status_args:
        tensor_parallel = _opt_pos_int(
            _extract_cli_arg(status_args, ("-tp", "--tensor-parallel"))
        )

    if data_parallel is None and health:
        data_parallel = _opt_pos_int(health.get("data_parallel"))
    if data_parallel is None and status_args:
        data_parallel = _opt_pos_int(
            _extract_cli_arg(status_args, ("-dp", "--data-parallel"))
        )

    if gpu_count is None and health:
        gpu_count = _opt_pos_int(health.get("gpu_count"))

    if nvlink is None and health and isinstance(health.get("nvlink"), bool):
        nvlink = health["nvlink"]

    if weight_quant == "Unknown":
        model_path_str = str(
            model_entry.get("meta", {}).get("path", "")
            if isinstance(model_entry.get("meta"), dict)
            else ""
        )
        weight_quant = _infer_quant_from_strings(model_alias, model_path_str)

    launch_env = {
        k: v
        for k, v in (meta.get("launch_env") or {}).items()
        if isinstance(k, str) and isinstance(v, str)
    }
    if not launch_env:
        for env_key in ("STRATA_ROUTE_TAIL_SKIP", "CUDA_VISIBLE_DEVICES"):
            if env_key in os.environ:
                launch_env[env_key] = os.environ[env_key]

    return DeploymentTuple(
        engine=engine,
        engine_version=engine_version,
        model_alias=model_alias,
        weight_quant=weight_quant,
        kv_quant=kv_quant,
        kv_type=kv_type,
        routing_mode=routing_mode,
        speculative_mode=spec_mode,
        thinking_default=thinking_default,
        parallel_slots=parallel_slots,
        max_context=max_context,
        split_mode=split_mode,
        tensor_parallel=tensor_parallel,
        data_parallel=data_parallel,
        gpu_count=gpu_count,
        nvlink=nvlink,
        host=str(meta.get("host") or host),
        hardware_profile=str(meta.get("hardware_profile") or hw_profile),
        launch_env=launch_env,
        extra_meta=meta,
    )


def deployment_tuple_to_dict(dt: DeploymentTuple) -> dict[str, Any]:
    """Convert DeploymentTuple to a plain JSON-serializable dictionary."""
    return asdict(dt)
