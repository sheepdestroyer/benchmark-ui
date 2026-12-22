"""Typed artifact loaders and validators for Benchmark UI v2.

Supports:
  - ``eval-candidate-v2`` (and backwards-compatible raw ``v1`` ``eval_candidate.py`` JSON)
  - ``harness-bench-v2`` (and v1 ``homelab_harness_bench.py`` / standalone Goose JSON)
  - ``routing-snapshot-v2`` (``pareto_frontier``, ``cache_sweep``, ``ssim_cutoff``,
    ``spillover_sweep``, ``spend_logs``, ``scorecard``, plus raw AAII / ssim / cache-sweep JSON)
  - Read-only legacy ``run_*.json`` archive files (2026-07..11)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EVAL_SCHEMA_VERSION = "eval-candidate-v2"
HARNESS_SCHEMA_VERSION = "harness-bench-v2"
ROUTING_SCHEMA_VERSION = "routing-snapshot-v2"

VALID_ROUTING_KINDS: frozenset[str] = frozenset(
    {
        "pareto_frontier",
        "cache_sweep",
        "ssim_cutoff",
        "spillover_sweep",
        "spend_logs",
        "scorecard",
    }
)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _infer_model_tier(model: str) -> str:
    low = model.lower()
    if any(
        tok in low
        for tok in (
            "local",
            "x570",
            "gx10",
            "glimmer",
            "mistral-5",
            "mistral5",
            "qwen3.8",
        )
    ):
        return "local"
    if any(tok in low for tok in ("ember", "flash", "mini", "nano", "haiku", "free")):
        return "cheap_cloud"
    return "frontier"


@dataclass(frozen=True)
class EvalCandidateRecord:
    """Normalized 5-dimension local LLM candidate evaluation record."""

    label: str
    endpoint: str
    model: str
    profile: str
    timestamp: str
    schema_version: str
    source_path: str = ""
    source_tier: str = "history"
    deployment_tuple: dict[str, Any] = field(default_factory=dict)
    speed: dict[str, Any] = field(default_factory=dict)
    hermes_tools: dict[str, Any] = field(default_factory=dict)
    coding: dict[str, Any] = field(default_factory=dict)
    ocr: dict[str, Any] = field(default_factory=dict)
    mrcr: dict[str, Any] = field(default_factory=dict)
    hass: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def curve_at(self, target_ctx: int) -> dict[str, Any]:
        """Return the speed curve row matching ``target_ctx`` (or empty dict)."""
        for row in _as_list(self.speed.get("curves")):
            if isinstance(row, dict) and row.get("target_ctx") == target_ctx:
                return row
        return {}

    def concurrency_rows(self) -> list[dict[str, Any]]:
        """Return valid concurrency scaling rows sorted by concurrency."""
        rows = [
            r for r in _as_list(self.speed.get("concurrency")) if isinstance(r, dict)
        ]
        return sorted(rows, key=lambda r: int(r.get("concurrency") or 0))

    def max_concurrency_row(self) -> dict[str, Any]:
        """Return the highest-concurrency row (or empty dict)."""
        rows = self.concurrency_rows()
        return rows[-1] if rows else {}


@dataclass(frozen=True)
class HarnessBenchRecord:
    """Normalized multi-harness coding benchmark record."""

    label: str
    model: str
    tier: str
    timestamp: str
    repeats: int
    tasks: list[str]
    harnesses: list[str]
    schema_version: str
    by_harness: dict[str, dict[str, Any]]
    runs: list[dict[str, Any]]
    source_path: str = ""
    source_tier: str = "history"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoutingSnapshotRecord:
    """Normalized LLM-Routing / Switchyard / Langfuse / Pareto / Spillover snapshot."""

    kind: str
    timestamp: str
    schema_version: str
    payload: dict[str, Any]
    label: str = ""
    source_path: str = ""
    source_tier: str = "snapshot"


@dataclass(frozen=True)
class LegacyRunRecord:
    """Read-only summary of a pre-v2 ``history/run_*.json`` artifact."""

    filename: str
    timestamp: str
    endpoint: str
    model_name: str
    base_quant: str
    kv_quant: str
    prefill_tok_s: float | None
    decode_tok_s: float | None
    ttft_s: float | None
    source_path: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


ArtifactRecord = (
    EvalCandidateRecord | HarnessBenchRecord | RoutingSnapshotRecord | LegacyRunRecord
)


def _infer_routing_kind(data: dict[str, Any]) -> str | None:
    if data.get("schema_version") == ROUTING_SCHEMA_VERSION:
        kind = str(data.get("kind") or "")
        return kind if kind in VALID_ROUTING_KINDS else None
    if "scores" in data and "index_total_cost_usd" in data:
        return "pareto_frontier"
    if "limits_swept" in data and "A0_empirical_real_penalties" in data:
        return "cache_sweep"
    if "tasks" in data and isinstance(data.get("tasks"), list) and data["tasks"]:
        first = data["tasks"][0]
        if isinstance(first, dict) and "capable_score" in first:
            return "ssim_cutoff"
    return None


def detect_artifact_kind(data: Any) -> str:
    """Classify a decoded JSON object into ``eval``, ``harness``, ``routing``, ``legacy``, or ``unknown``."""
    if not isinstance(data, dict):
        return "unknown"
    schema = str(data.get("schema_version") or "")
    if schema == EVAL_SCHEMA_VERSION:
        return "eval"
    if schema == HARNESS_SCHEMA_VERSION:
        return "harness"
    if _infer_routing_kind(data) is not None:
        return "routing"
    if "speed" in data and isinstance(data.get("speed"), dict) and "label" in data:
        return "eval"
    if (
        isinstance(data.get("summary"), dict)
        and isinstance(data.get("metadata"), dict)
        and ("by_harness" in data["summary"] or "harness" in data["summary"])
    ):
        return "harness"
    if "run_metadata" in data and "model_settings" in data:
        return "legacy"
    return "unknown"


def load_eval_candidate(
    data: dict[str, Any],
    *,
    source_path: str = "",
    source_tier: str = "history",
) -> EvalCandidateRecord:
    """Validate and normalize an ``eval-candidate-v2`` (or raw v1) JSON dict."""
    if not isinstance(data.get("speed"), dict):
        raise ValueError("Eval candidate artifact missing 'speed' object")
    label = str(data.get("label") or "").strip()
    if not label:
        raise ValueError("Eval candidate artifact missing 'label'")
    return EvalCandidateRecord(
        label=label,
        endpoint=str(data.get("endpoint") or ""),
        model=str(data.get("model") or ""),
        profile=str(data.get("profile") or "unknown"),
        timestamp=str(data.get("timestamp") or ""),
        schema_version=str(data.get("schema_version") or "eval-candidate-v1"),
        source_path=source_path,
        source_tier=source_tier,
        deployment_tuple=_as_dict(data.get("deployment_tuple")),
        speed=_as_dict(data.get("speed")),
        hermes_tools=_as_dict(data.get("hermes_tools")),
        coding=_as_dict(data.get("coding")),
        ocr=_as_dict(data.get("ocr")),
        mrcr=_as_dict(data.get("mrcr")),
        hass=_as_dict(data.get("hass")),
        raw=data,
    )


def load_harness_bench(
    data: dict[str, Any],
    *,
    source_path: str = "",
    source_tier: str = "history",
) -> HarnessBenchRecord:
    """Validate and normalize a ``harness-bench-v2`` (or v1 / standalone Goose) dict."""
    meta = _as_dict(data.get("metadata"))
    summary = _as_dict(data.get("summary"))
    if not meta or not summary:
        raise ValueError("Harness benchmark artifact missing 'metadata' or 'summary'")

    by_harness_raw = summary.get("by_harness")
    by_harness: dict[str, dict[str, Any]] = {}
    if isinstance(by_harness_raw, dict):
        for name, stats in by_harness_raw.items():
            if isinstance(stats, dict):
                by_harness[str(name)] = stats
    elif isinstance(summary.get("harness"), str):
        raw_name = str(summary["harness"])
        canonical = raw_name.split("-", 1)[0].lower()
        by_harness[canonical] = summary
    else:
        raise ValueError("Harness benchmark summary missing 'by_harness' or 'harness'")

    model = str(meta.get("model") or "unknown")
    timestamp = str(
        meta.get("timestamp")
        or meta.get("finished_utc")
        or meta.get("started_utc")
        or ""
    )
    repeats = int(summary.get("repeats") or meta.get("repeats") or 1)
    tasks = [str(t) for t in _as_list(meta.get("tasks"))]
    harnesses = sorted(by_harness.keys())
    label = f"{model} ({', '.join(harnesses)})"
    runs = [r for r in _as_list(data.get("runs")) if isinstance(r, dict)]

    return HarnessBenchRecord(
        label=label,
        model=model,
        tier=_infer_model_tier(model),
        timestamp=timestamp,
        repeats=repeats,
        tasks=tasks,
        harnesses=harnesses,
        schema_version=str(data.get("schema_version") or "harness-bench-v1"),
        by_harness=by_harness,
        runs=runs,
        source_path=source_path,
        source_tier=source_tier,
        metadata=meta,
    )


def load_routing_snapshot(
    data: dict[str, Any],
    *,
    source_path: str = "",
    source_tier: str = "snapshot",
) -> RoutingSnapshotRecord:
    """Validate and normalize a ``routing-snapshot-v2`` (or compatible raw) dict."""
    kind = _infer_routing_kind(data)
    if kind is None:
        raise ValueError("Unrecognized routing snapshot kind or schema")
    ts = str(data.get("timestamp") or data.get("_updated") or data.get("run_ts") or "")
    label = str(data.get("label") or f"{kind}:{ts or 'latest'}")
    return RoutingSnapshotRecord(
        kind=kind,
        timestamp=ts,
        schema_version=str(data.get("schema_version") or ROUTING_SCHEMA_VERSION),
        payload=data,
        label=label,
        source_path=source_path,
        source_tier=source_tier,
    )


def _opt_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def load_legacy_run(
    data: dict[str, Any],
    *,
    filename: str = "",
    source_path: str = "",
) -> LegacyRunRecord:
    """Load a read-only legacy ``run_*.json`` file without mutating it."""
    rmeta = _as_dict(data.get("run_metadata"))
    mset = _as_dict(data.get("model_settings"))
    tmet = _as_dict(data.get("throughput_metrics"))
    if not rmeta or not mset:
        raise ValueError("Legacy run missing 'run_metadata' or 'model_settings'")
    return LegacyRunRecord(
        filename=filename,
        timestamp=str(rmeta.get("timestamp") or ""),
        endpoint=str(rmeta.get("target_endpoint") or ""),
        model_name=str(mset.get("model_name") or mset.get("alias") or "unknown"),
        base_quant=str(mset.get("base_quantization") or "Unknown"),
        kv_quant=str(mset.get("kv_cache_quant") or "Unknown"),
        prefill_tok_s=_opt_float(tmet.get("prefill_speed")),
        decode_tok_s=_opt_float(tmet.get("decode_speed")),
        ttft_s=_opt_float(tmet.get("ttft")),
        source_path=source_path,
        raw=data,
    )


def parse_artifact(
    data: Any,
    *,
    source_path: str = "",
    source_tier: str = "history",
    filename: str = "",
) -> ArtifactRecord:
    """Auto-detect and parse any supported Benchmark UI v2 JSON artifact."""
    kind = detect_artifact_kind(data)
    if kind == "eval":
        return load_eval_candidate(
            data, source_path=source_path, source_tier=source_tier
        )
    if kind == "harness":
        return load_harness_bench(
            data, source_path=source_path, source_tier=source_tier
        )
    if kind == "routing":
        return load_routing_snapshot(
            data, source_path=source_path, source_tier=source_tier
        )
    if kind == "legacy":
        return load_legacy_run(data, filename=filename, source_path=source_path)
    raise ValueError("Unsupported or unrecognized benchmark JSON artifact")
