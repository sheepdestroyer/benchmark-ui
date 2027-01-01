"""Typed artifact loaders and validators for Benchmark UI v2.

Supports:
  - ``eval-candidate-v2`` (and backwards-compatible raw ``v1`` ``eval_candidate.py`` JSON)
  - ``harness-bench-v2`` (and v1 ``homelab_harness_bench.py`` / standalone Goose JSON)
  - ``terminal-bench-v1`` (and raw Harbor ``result.json`` job summaries)
  - ``routing-snapshot-v2`` (``pareto_frontier``, ``cache_sweep``, ``ssim_cutoff``,
    ``spillover_sweep``, ``spend_logs``, ``scorecard``, plus raw AAII / ssim / cache-sweep JSON)
  - Read-only legacy ``run_*.json`` archive files (2026-07..11)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

EVAL_SCHEMA_VERSION = "eval-candidate-v2"
HARNESS_SCHEMA_VERSION = "harness-bench-v2"
ROUTING_SCHEMA_VERSION = "routing-snapshot-v2"
TB41_SCHEMA_VERSION = "terminal-bench-v1"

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


def _opt_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _opt_int(value: Any) -> int:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0, int(value))
    return 0


def _parse_iso_duration_s(started: Any, finished: Any) -> float | None:
    if not isinstance(started, str) or not isinstance(finished, str):
        return None
    s_txt = started.strip()
    f_txt = finished.strip()
    if not s_txt or not f_txt:
        return None
    if s_txt.endswith("Z"):
        s_txt = s_txt[:-1] + "+00:00"
    if f_txt.endswith("Z"):
        f_txt = f_txt[:-1] + "+00:00"
    try:
        dt_s = datetime.fromisoformat(s_txt)
        dt_f = datetime.fromisoformat(f_txt)
    except ValueError:
        return None
    return max(0.0, round((dt_f - dt_s).total_seconds(), 3))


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
class TerminalBenchRecord:
    """Normalized Harbor Terminal-Bench 4.1 (``terminal-bench-v1``) summary record."""

    label: str
    dataset: str
    tier: str
    agent: str
    model: str
    host: str
    repeats: int
    timestamp: str
    schema_version: str
    pass_rate: float
    passed_trials: int
    total_trials: int
    errored_trials: int
    mean_wall_s: float | None
    by_domain: dict[str, dict[str, Any]]
    token_usage: dict[str, Any]
    trials: list[dict[str, Any]]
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
    EvalCandidateRecord
    | HarnessBenchRecord
    | TerminalBenchRecord
    | RoutingSnapshotRecord
    | LegacyRunRecord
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
    """Classify a decoded JSON object into ``eval``, ``harness``, ``terminal_bench``, ``routing``, ``legacy``, or ``unknown``."""
    if not isinstance(data, dict):
        return "unknown"
    schema = str(data.get("schema_version") or "")
    if schema == EVAL_SCHEMA_VERSION:
        return "eval"
    if schema == HARNESS_SCHEMA_VERSION:
        return "harness"
    if schema == TB41_SCHEMA_VERSION:
        return "terminal_bench"
    if _infer_routing_kind(data) is not None:
        return "routing"
    if "trial_results" in data and isinstance(data.get("stats"), dict):
        return "terminal_bench"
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


def _extract_trial_reward(trial: dict[str, Any]) -> float | None:
    vr = _as_dict(trial.get("verifier_result"))
    rewards = _as_dict(vr.get("rewards"))
    if "reward" in rewards:
        return _opt_float(rewards.get("reward"))
    for val in rewards.values():
        parsed = _opt_float(val)
        if parsed is not None:
            return parsed
    return _opt_float(trial.get("reward"))


def normalize_tb41_summary(
    job_result: dict[str, Any],
    *,
    trials: list[dict[str, Any]] | None = None,
    task_domains: dict[str, str] | None = None,
    dataset: str = "",
    tier: str = "custom",
    agent: str = "",
    model: str = "",
    host: str = "",
    repeats: int | None = None,
    label: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize a Harbor ``result.json`` and/or trial list into a ``terminal-bench-v1`` dict."""
    raw_trials_src = (
        trials
        if trials is not None
        else (
            job_result.get("trial_results")
            if isinstance(job_result.get("trial_results"), list)
            else job_result.get("trials")
        )
    )
    raw_trials = [t for t in _as_list(raw_trials_src) if isinstance(t, dict)]
    stats = _as_dict(job_result.get("stats"))
    domains_map = task_domains or {}

    resolved_agent = agent.strip()
    resolved_model = model.strip()
    norm_trials: list[dict[str, Any]] = []
    per_task_counts: dict[str, int] = {}
    domain_totals: dict[str, list[int]] = {}
    walls: list[float] = []
    sum_in = 0
    sum_cache = 0
    sum_out = 0
    sum_cost = 0.0

    for item in raw_trials:
        task_name = str(item.get("task_name") or item.get("task") or "unknown")
        bare_task_name = task_name.removeprefix("terminal-bench/")
        trial_name = str(item.get("trial_name") or task_name)
        domain = (
            domains_map.get(task_name)
            or domains_map.get(bare_task_name)
            or str(item.get("domain") or "unknown")
        )

        agent_info = _as_dict(item.get("agent_info"))
        if not resolved_agent and agent_info.get("name"):
            resolved_agent = str(agent_info["name"])
        model_info = _as_dict(agent_info.get("model_info"))
        if not resolved_model and model_info.get("name"):
            resolved_model = str(model_info["name"])

        reward = _extract_trial_reward(item)
        raw_passed = item.get("passed")
        passed = (
            raw_passed
            if isinstance(raw_passed, bool)
            else (reward is not None and reward >= 1.0)
        )
        errored = bool(item.get("exception_info")) or bool(item.get("errored"))

        wall_s = _opt_float(item.get("wall_s"))
        if wall_s is None:
            wall_s = _parse_iso_duration_s(
                item.get("started_at"), item.get("finished_at")
            )
        if wall_s is None:
            ae = _as_dict(item.get("agent_execution"))
            wall_s = _parse_iso_duration_s(ae.get("started_at"), ae.get("finished_at"))
        if wall_s is not None:
            walls.append(wall_s)

        ar = _as_dict(item.get("agent_result"))
        t_in = _opt_int(ar.get("n_input_tokens") or item.get("input_tokens"))
        t_cache = _opt_int(ar.get("n_cache_tokens") or item.get("cache_tokens"))
        t_out = _opt_int(ar.get("n_output_tokens") or item.get("output_tokens"))
        t_cost = _opt_float(ar.get("cost_usd"))
        if t_cost is None:
            t_cost = _opt_float(item.get("cost_usd")) or 0.0

        sum_in += t_in
        sum_cache += t_cache
        sum_out += t_out
        sum_cost += t_cost
        per_task_counts[task_name] = per_task_counts.get(task_name, 0) + 1
        bucket = domain_totals.setdefault(domain, [0, 0])
        bucket[1] += 1
        if passed:
            bucket[0] += 1

        norm_trials.append(
            {
                "task_name": task_name,
                "trial_name": trial_name,
                "domain": domain,
                "passed": passed,
                "reward": reward,
                "wall_s": wall_s,
                "errored": errored,
                "input_tokens": t_in,
                "cache_tokens": t_cache,
                "output_tokens": t_out,
                "cost_usd": round(t_cost, 6),
            }
        )

    total_trials = (
        len(norm_trials)
        if norm_trials
        else _opt_int(
            stats.get("n_completed_trials") or job_result.get("n_total_trials")
        )
    )
    passed_trials = sum(1 for t in norm_trials if t["passed"])
    errored_trials = (
        sum(1 for t in norm_trials if t["errored"])
        if norm_trials
        else _opt_int(stats.get("n_errored_trials"))
    )
    pass_rate = round(passed_trials / total_trials, 4) if total_trials > 0 else 0.0

    by_domain = {
        dom: {
            "passed": counts[0],
            "total": counts[1],
            "pass_rate": round(counts[0] / counts[1], 4),
        }
        for dom, counts in sorted(domain_totals.items())
    }
    mean_wall_s = round(sum(walls) / len(walls), 3) if walls else None

    stats_in = stats.get("n_input_tokens")
    stats_cache = stats.get("n_cache_tokens")
    stats_out = stats.get("n_output_tokens")
    stats_cost = _opt_float(stats.get("cost_usd"))
    token_usage = {
        "input_tokens": _opt_int(stats_in) if stats_in is not None else sum_in,
        "cache_tokens": _opt_int(stats_cache) if stats_cache is not None else sum_cache,
        "output_tokens": _opt_int(stats_out) if stats_out is not None else sum_out,
        "cost_usd": round(stats_cost if stats_cost is not None else sum_cost, 6),
    }

    resolved_repeats = (
        repeats
        if repeats is not None and repeats > 0
        else (max(per_task_counts.values()) if per_task_counts else 1)
    )
    resolved_dataset = (
        dataset.strip()
        or str(job_result.get("dataset") or "")
        or "terminal-bench/terminal-bench-cpu-only@4.1.0"
    )
    resolved_agent = resolved_agent or str(job_result.get("agent") or "unknown")
    default_model = "" if resolved_agent == "oracle" else "unknown"
    resolved_model = resolved_model or str(job_result.get("model") or default_model)
    resolved_host = host.strip() or str(job_result.get("host") or "x570")
    timestamp = str(
        job_result.get("finished_at")
        or job_result.get("started_at")
        or job_result.get("timestamp")
        or ""
    )
    default_label = "-".join(
        part for part in (resolved_host, resolved_model, resolved_agent, tier) if part
    )
    resolved_label = (
        label.strip() or str(job_result.get("label") or "").strip() or default_label
    )

    merged_meta = dict(_as_dict(job_result.get("metadata")))
    if metadata:
        merged_meta.update(metadata)
    if job_result.get("id") and "job_id" not in merged_meta:
        merged_meta["job_id"] = str(job_result["id"])

    return {
        "schema_version": TB41_SCHEMA_VERSION,
        "label": resolved_label,
        "dataset": resolved_dataset,
        "tier": tier,
        "agent": resolved_agent,
        "model": resolved_model,
        "host": resolved_host,
        "repeats": resolved_repeats,
        "timestamp": timestamp,
        "pass_rate": pass_rate,
        "passed_trials": passed_trials,
        "total_trials": total_trials,
        "errored_trials": errored_trials,
        "mean_wall_s": mean_wall_s,
        "by_domain": by_domain,
        "token_usage": token_usage,
        "trials": norm_trials,
        "metadata": merged_meta,
    }


def load_terminal_bench(
    data: dict[str, Any],
    *,
    source_path: str = "",
    source_tier: str = "history",
) -> TerminalBenchRecord:
    """Validate and load a ``terminal-bench-v1`` (or raw Harbor ``result.json``) dict."""
    if data.get("schema_version") == TB41_SCHEMA_VERSION:
        label = str(data.get("label") or "").strip()
        if not label:
            raise ValueError("Terminal-Bench artifact missing 'label'")
        normalized = data
    elif "trial_results" in data and isinstance(data.get("stats"), dict):
        normalized = normalize_tb41_summary(data)
    else:
        raise ValueError(
            "Terminal-Bench artifact missing 'terminal-bench-v1' schema or Harbor 'trial_results'/'stats'"
        )

    raw_by_domain = _as_dict(normalized.get("by_domain"))
    by_domain = {
        str(k): dict(v) for k, v in raw_by_domain.items() if isinstance(v, dict)
    }
    agent_val = str(normalized.get("agent") or "unknown")
    default_model = "" if agent_val == "oracle" else "unknown"
    return TerminalBenchRecord(
        label=str(normalized.get("label") or ""),
        dataset=str(normalized.get("dataset") or ""),
        tier=str(normalized.get("tier") or "custom"),
        agent=agent_val,
        model=str(normalized.get("model") or default_model),
        host=str(normalized.get("host") or "unknown"),
        repeats=max(1, _opt_int(normalized.get("repeats") or 1)),
        timestamp=str(normalized.get("timestamp") or ""),
        schema_version=TB41_SCHEMA_VERSION,
        pass_rate=_opt_float(normalized.get("pass_rate")) or 0.0,
        passed_trials=_opt_int(normalized.get("passed_trials")),
        total_trials=_opt_int(normalized.get("total_trials")),
        errored_trials=_opt_int(normalized.get("errored_trials")),
        mean_wall_s=_opt_float(normalized.get("mean_wall_s")),
        by_domain=by_domain,
        token_usage=_as_dict(normalized.get("token_usage")),
        trials=[t for t in _as_list(normalized.get("trials")) if isinstance(t, dict)],
        source_path=source_path,
        source_tier=source_tier,
        metadata=_as_dict(normalized.get("metadata")),
    )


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
    if kind == "terminal_bench":
        return load_terminal_bench(
            data, source_path=source_path, source_tier=source_tier
        )
    if kind == "routing":
        return load_routing_snapshot(
            data, source_path=source_path, source_tier=source_tier
        )
    if kind == "legacy":
        return load_legacy_run(data, filename=filename, source_path=source_path)
    raise ValueError("Unsupported or unrecognized benchmark JSON artifact")
