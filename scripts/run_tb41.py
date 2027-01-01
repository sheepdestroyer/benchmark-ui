#!/usr/bin/env python3
"""LAN-only Harbor v0.32.0 wrapper for Terminal-Bench 4.1 CPU evaluations on x570.

Enforces x570 operational safety guardrails:
  - Pins CPU-only dataset ``terminal-bench/terminal-bench-cpu-only@4.1.0`` (63 tasks; never H100 GPU tasks)
  - Strictly LAN-only by default: enforces ``X-Lan-Only: true`` and refuses non-LAN endpoints
    or paid cloud models unless ``--allow-cloud`` is explicitly set
  - Verifies SELinux ``container_file_t`` on ``--jobs-dir`` (or runs ``chcon -R -t container_file_t``)
  - Wraps execution in ``systemd-run --user --scope -p MemoryHigh=70G -p MemoryMax=80G -p CPUQuota=2400%``
    (skippable via ``--no-scope`` for tests)
  - Passes ``--env podman``, ``--delete``, ``--agent-timeout-multiplier 0.125`` (preserving full
    verifier timeouts), ``terminal-bench/<task>`` task filters, ``PODMAN_COMPOSE_WARNING_LOGS=false``
    + LAN CA bundle env, ``pi`` TLS/DNS compose overlay, and per-trial unique ``x-session-id``
  - Summarizes Harbor outputs into ``terminal-bench-v1`` JSON for Benchmark UI history
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core.schemas import normalize_tb41_summary
from core.storage import atomic_write_json
from utils import validate_endpoint_url

DEFAULT_DATASET = "terminal-bench/terminal-bench-cpu-only@4.1.0"
TASK_ORG_PREFIX = "terminal-bench/"
DEFAULT_ENDPOINT = "https://llm-routing.vendeuvre.lan/v1"
DEFAULT_JOBS_DIR = Path("/mnt/DATA/boy/prod/benchmark-ui/data/tb41_jobs")
DEFAULT_CA_BUNDLE = Path("/mnt/DATA/boy/prod/haproxy/certs/ca-bundle.crt")
CONTAINER_CA_BUNDLE = "/etc/ssl/certs/ca-bundle.crt"
DEFAULT_PI_COMPOSE_OVERLAY = Path(
    "/mnt/DATA/boy/dev/tb41-runs/tb41-lan-tls-overlay.yaml"
)
REFERENCE_PI_COMPOSE_OVERLAY = Path(__file__).with_name("tb41-lan-tls-overlay.yaml")
DEFAULT_PI_CONTEXT_WINDOW = 1048576
DEFAULT_PI_MAX_OUTPUT_TOKENS = 16384
DEFAULT_REPEATS = 3
DEFAULT_AGENT_TIMEOUT_MULTIPLIER = 0.125
DEFAULT_TIMEOUT_MULTIPLIER = DEFAULT_AGENT_TIMEOUT_MULTIPLIER
DEFAULT_API_KEY_NAME = "ROUTER_API_KEY"
SCOPE_PROPERTIES: tuple[str, ...] = (
    "MemoryHigh=70G",
    "MemoryMax=80G",
    "CPUQuota=2400%",
)
ALLOWED_AGENTS: tuple[str, ...] = ("oracle", "terminus-2", "pi")
TIER_CHOICES: tuple[str, ...] = ("smoke", "curated15", "standard56", "heavy7", "all")

LAN_MODEL_PREFIXES: tuple[str, ...] = ("local-", "x570-", "gx10-")
LAN_EXACT_MODELS: frozenset[str] = frozenset({"route/lan-auto"})
CLOUD_MODEL_BLOCKLIST: tuple[str, ...] = (
    "openrouter",
    "route/auto",
    "route/stage-coding",
    "route/plan-execute",
    "free-cloud",
    "gpt-",
    "claude",
    "gemini",
    "deepseek",
    "muse-ember",
)

# Verified 63 CPU tasks and 7 domains from Harbor Hub
# ``terminal-bench/terminal-bench-cpu-only@4.1.0`` (0 GPU tasks).
TB41_CPU_TASKS: dict[str, str] = {
    # Hardware (5)
    "cad-model": "Hardware",
    "freecad-impeller": "Hardware",
    "freecad-platform-drawing": "Hardware",
    "freecad-spring-clip": "Hardware",
    "retro-console-soc": "Hardware",
    # ML (8)
    "batched-eval-parity": "ML",
    "embedding-drift-monitor": "ML",
    "mp-checkpoint-consolidation": "ML",
    "pretrain-shard-corruption": "ML",
    "risk-scorer-replay": "ML",
    "sglang-qwen-burst": "ML",
    "vllm-deepseek-streaming": "ML",
    "vpp-loss-divergence": "ML",
    # Media (4)
    "layout-config-recreation": "Media",
    "layout-config-recreation2": "Media",
    "music-harmony": "Media",
    "satb-audio-transcription": "Media",
    # Operations (9)
    "cargo-flight-dispatch": "Operations",
    "ctr-optimization": "Operations",
    "fin-saccr-rwa": "Operations",
    "freight-dispatch-shift": "Operations",
    "heat-pump-warranty": "Operations",
    "intrastat-meldung": "Operations",
    "legacy-utility-triage": "Operations",
    "medical-claims-processing": "Operations",
    "production-planning": "Operations",
    # Science (14)
    "atrx-vep-crispr": "Science",
    "biped-contact-dynamics": "Science",
    "coq-block-bound": "Science",
    "foodstuff-beta-activity": "Science",
    "glycan-ms2-elucidation": "Science",
    "gsea-proteomics": "Science",
    "hof-topology-interpenetration": "Science",
    "ks-solver-cpp": "Science",
    "lake-temp-glm": "Science",
    "protein-autointerp-disulfide": "Science",
    "roy-polymorph-cn": "Science",
    "sound-change-cascade": "Science",
    "takens-embedding-lean": "Science",
    "wdm-design": "Science",
    # Security (5)
    "formal-crypto": "Security",
    "html-js-filter": "Security",
    "interleaved-vigenere": "Security",
    "shadow-relay": "Security",
    "uefi-bootkit": "Security",
    # Software (18)
    "bun-sourcemap-leak": "Software",
    "cumulative-layout-shift": "Software",
    "data-anonymization": "Software",
    "distributed-dedup": "Software",
    "kv-live-surgery": "Software",
    "live-database-cutover": "Software",
    "mvcc-lsm-compaction": "Software",
    "nextjs-performance": "Software",
    "ontology-kg-querying": "Software",
    "payments-pipeline-fix": "Software",
    "photonic-waveguide-routing": "Software",
    "react-lead-form": "Software",
    "rs-archive-clone": "Software",
    "session-window-debug": "Software",
    "telecom-entity-resolution": "Software",
    "vba-userform-port": "Software",
    "vf2-speedup-networkx": "Software",
    "wal-recovery-ordering": "Software",
}

# 7 heavy tasks requiring >8 GiB RAM (16 GiB) or 8 GiB + 8 CPUs -> default n_concurrent=2.
HEAVY7_TASKS: tuple[str, ...] = (
    "distributed-dedup",
    "lake-temp-glm",
    "live-database-cutover",
    "medical-claims-processing",
    "takens-embedding-lean",
    "uefi-bootkit",
    "wdm-design",
)

STANDARD56_TASKS: tuple[str, ...] = tuple(
    sorted(set(TB41_CPU_TASKS) - set(HEAVY7_TASKS))
)

# Stratified 15-task CPU subset spanning all 7 domains (every task <= 8 GiB RAM and <= 4 CPUs).
CURATED15_TASKS: tuple[str, ...] = (
    # Software (4)
    "bun-sourcemap-leak",
    "mvcc-lsm-compaction",
    "vf2-speedup-networkx",
    "wal-recovery-ordering",
    # Science (3)
    "coq-block-bound",
    "gsea-proteomics",
    "ks-solver-cpp",
    # Operations (2)
    "cargo-flight-dispatch",
    "fin-saccr-rwa",
    # ML (2)
    "batched-eval-parity",
    "vllm-deepseek-streaming",
    # Hardware (2)
    "freecad-spring-clip",
    "retro-console-soc",
    # Security (1)
    "interleaved-vigenere",
    # Media (1)
    "music-harmony",
)

SMOKE_TASKS: tuple[str, ...] = (
    "batched-eval-parity",
    "music-harmony",
    "wal-recovery-ordering",
)


def validate_dataset(dataset: str) -> str:
    """Require a version-pinned CPU-only Terminal-Bench dataset (never GPU tasks)."""
    cleaned = dataset.strip()
    if not cleaned:
        raise ValueError("Dataset cannot be empty.")
    low = cleaned.lower()
    if "cpu" not in low:
        raise ValueError(
            f"Refusing non-CPU dataset '{cleaned}': Terminal-Bench runs on x570 MUST use a CPU-only dataset."
        )
    if "@" not in cleaned or not cleaned.rsplit("@", 1)[1]:
        raise ValueError(
            f"Dataset '{cleaned}' must pin an explicit version (e.g. {DEFAULT_DATASET})."
        )
    return cleaned


def is_lan_endpoint(endpoint: str) -> bool:
    """Return True if ``endpoint`` resolves strictly to loopback or local ``*.vendeuvre.lan`` / RFC1918."""
    clean = validate_endpoint_url(endpoint, allow_private=True)
    host = (urlparse(clean).hostname or "").lower()
    if host == "localhost" or host.endswith(".vendeuvre.lan"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def is_lan_model(model: str) -> bool:
    """Return True iff ``model`` targets strictly LAN-local pools/hosts (never cloud)."""
    bare = model.strip().lower()
    if not bare:
        return False
    for prefix in ("openai/", "litellm/", "custom/"):
        if bare.startswith(prefix):
            bare = bare[len(prefix) :]
            break
    if any(tok in bare for tok in CLOUD_MODEL_BLOCKLIST):
        return False
    return bare in LAN_EXACT_MODELS or bare.startswith(LAN_MODEL_PREFIXES)


def enforce_lan_guardrails(
    endpoint: str,
    model: str | None,
    *,
    agent: str,
    allow_cloud: bool = False,
) -> None:
    """Reject non-LAN endpoints or paid cloud models unless ``allow_cloud=True`` or ``agent='oracle'``."""
    if agent == "oracle":
        return
    clean_ep = validate_endpoint_url(endpoint, allow_private=True)
    if not model or not model.strip():
        raise ValueError(f"--model is required for agent '{agent}'.")
    if allow_cloud:
        return
    if not is_lan_endpoint(clean_ep):
        raise ValueError(
            f"Refusing non-LAN endpoint '{clean_ep}' without --allow-cloud."
        )
    if not is_lan_model(model):
        raise ValueError(
            f"Refusing non-LAN / cloud model '{model}' without --allow-cloud."
        )


def resolve_tier_tasks(tier: str) -> list[str]:
    """Return ordered task list for the requested TB 4.1 tier."""
    if tier == "smoke":
        return list(SMOKE_TASKS)
    if tier == "curated15":
        return list(CURATED15_TASKS)
    if tier == "standard56":
        return list(STANDARD56_TASKS)
    if tier == "heavy7":
        return list(HEAVY7_TASKS)
    if tier == "all":
        return sorted(TB41_CPU_TASKS)
    raise ValueError(
        f"Unknown tier '{tier}'. Expected one of: {', '.join(TIER_CHOICES)}"
    )


def default_concurrency_for_tier(tier: str) -> int:
    """Select safe default ``--n-concurrent`` for the given tier on x570."""
    if tier == "heavy7":
        return 2
    if tier == "smoke":
        return 3
    return 6


def make_trial_session_id(trial_id: str | None = None) -> str:
    """Build a canonical ``tb41-<trial_id>`` session identifier for ``x-session-id``."""
    raw = (trial_id or uuid.uuid4().hex[:12]).strip()
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw).strip("-") or uuid.uuid4().hex[:12]
    return slug if slug.startswith("tb41-") else f"tb41-{slug}"


def ensure_selinux_context(jobs_dir: Path) -> bool:
    """Verify ``jobs_dir`` has SELinux ``container_file_t`` or relabel via ``chcon -R`` (SEL4)."""
    jobs_dir.mkdir(parents=True, exist_ok=True)
    stat_bin = shutil.which("stat")
    if stat_bin:
        probe = subprocess.run(
            [stat_bin, "-c", "%C", str(jobs_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0 and ":container_file_t:" in probe.stdout:
            return True

    chcon_bin = shutil.which("chcon")
    if not chcon_bin:
        return False
    proc = subprocess.run(
        [chcon_bin, "-R", "-t", "container_file_t", str(jobs_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit {proc.returncode}"
        raise RuntimeError(
            f"Failed to set SELinux container_file_t on {jobs_dir}: {detail}"
        )
    return True


def cleanup_jobs_dir(target_dir: Path) -> bool:
    """Safely remove container-written Harbor job artifacts via ``podman unshare rm -rf`` (P1)."""
    resolved = target_dir.expanduser().resolve()
    home = Path.home().resolve()
    if resolved == home or len(resolved.parts) < 3:
        raise ValueError(f"Refusing to delete unsafe directory path: {resolved}")
    if not resolved.exists():
        return True

    podman_bin = shutil.which("podman")
    if podman_bin:
        proc = subprocess.run(
            [podman_bin, "unshare", "rm", "-rf", str(resolved)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit {proc.returncode}"
            raise RuntimeError(f"podman unshare cleanup failed: {detail}")
        return True

    shutil.rmtree(resolved)
    return True


def build_harbor_env(
    base_env: dict[str, str] | None = None,
    *,
    ca_bundle: Path = DEFAULT_CA_BUNDLE,
) -> dict[str, str]:
    """Build Harbor subprocess env (suppress podman-compose banner & trust LAN CA)."""
    env = dict(os.environ if base_env is None else base_env)
    env["PODMAN_COMPOSE_WARNING_LOGS"] = "false"
    if ca_bundle.is_file():
        ca_str = str(ca_bundle)
        env["SSL_CERT_FILE"] = ca_str
        env["REQUESTS_CA_BUNDLE"] = ca_str
    return env


def ensure_pi_compose_overlay(
    overlay_path: Path = DEFAULT_PI_COMPOSE_OVERLAY,
    *,
    reference_path: Path = REFERENCE_PI_COMPOSE_OVERLAY,
) -> Path:
    """Ensure the Podman compose TLS/DNS overlay YAML exists for ``pi`` runs."""
    if overlay_path.is_file():
        return overlay_path
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_path.write_text(
        reference_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return overlay_path


def build_harbor_command(
    *,
    tier: str,
    agent: str,
    model: str | None,
    endpoint: str,
    jobs_dir: Path,
    job_name: str,
    dataset: str = DEFAULT_DATASET,
    repeats: int = DEFAULT_REPEATS,
    n_concurrent: int | None = None,
    agent_timeout_multiplier: float = DEFAULT_AGENT_TIMEOUT_MULTIPLIER,
    api_key_name: str | None = DEFAULT_API_KEY_NAME,
    trial_id: str | None = None,
    extra_docker_compose: Path | None = DEFAULT_PI_COMPOSE_OVERLAY,
    pi_context_window: int = DEFAULT_PI_CONTEXT_WINDOW,
    pi_max_output_tokens: int = DEFAULT_PI_MAX_OUTPUT_TOKENS,
    allow_cloud: bool = False,
    no_scope: bool = False,
    harbor_bin: str = "harbor",
) -> list[str]:
    """Assemble the validated ``systemd-run`` + ``harbor run`` command line."""
    if agent not in ALLOWED_AGENTS:
        raise ValueError(
            f"Unsupported agent '{agent}'. Expected one of: {', '.join(ALLOWED_AGENTS)}"
        )
    clean_dataset = validate_dataset(dataset)
    tasks = resolve_tier_tasks(tier)
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    resolved_conc = (
        n_concurrent if n_concurrent is not None else default_concurrency_for_tier(tier)
    )
    if resolved_conc < 1:
        raise ValueError(f"n_concurrent must be >= 1, got {resolved_conc}")
    if agent_timeout_multiplier <= 0.0 or agent_timeout_multiplier > 1.0:
        raise ValueError(
            f"agent_timeout_multiplier must be in (0.0, 1.0], got {agent_timeout_multiplier}"
        )

    enforce_lan_guardrails(endpoint, model, agent=agent, allow_cloud=allow_cloud)

    cmd: list[str] = [
        harbor_bin,
        "run",
        "-d",
        clean_dataset,
        "--env",
        "podman",
        "--agent",
        agent,
        "-o",
        str(jobs_dir),
        "--job-name",
        job_name,
        "-k",
        str(repeats),
        "-n",
        str(resolved_conc),
        "--agent-timeout-multiplier",
        str(agent_timeout_multiplier),
        "--delete",
        "--yes",
    ]

    if tier != "all":
        for task in tasks:
            cmd.extend(["-i", f"{TASK_ORG_PREFIX}{task}"])

    if agent != "oracle":
        assert model is not None
        cmd.extend(["-m", model.strip(), "--base-url", endpoint.strip().rstrip("/")])
        if api_key_name and api_key_name.strip():
            cmd.extend(["--api-key-name", api_key_name.strip()])

        if agent == "terminus-2":
            cmd.extend(["--ak", 'session_id_headers=["x-session-id"]'])
            if not allow_cloud:
                cmd.extend(
                    [
                        "--ak",
                        f"llm_call_kwargs={json.dumps({'extra_headers': {'X-Lan-Only': 'true'}}, separators=(',', ':'))}",
                    ]
                )
            if trial_id and repeats == 1:
                cmd.extend(["--ak", f"session_id={make_trial_session_id(trial_id)}"])
        else:
            if extra_docker_compose is not None:
                cmd.extend(["--extra-docker-compose", str(extra_docker_compose)])
            cmd.extend(
                [
                    "--api-format",
                    "openai_chat_completions",
                    "--ak",
                    f"context_window={pi_context_window}",
                    "--ak",
                    f"max_output_tokens={pi_max_output_tokens}",
                    "--ae",
                    f"NODE_EXTRA_CA_CERTS={CONTAINER_CA_BUNDLE}",
                    "--ae",
                    f"SSL_CERT_FILE={CONTAINER_CA_BUNDLE}",
                ]
            )

    if no_scope:
        return cmd

    scope_prefix: list[str] = ["systemd-run", "--user", "--scope"]
    for prop in SCOPE_PROPERTIES:
        scope_prefix.extend(["-p", prop])
    scope_prefix.append("--")
    return scope_prefix + cmd


def summarize_harbor_job(
    job_dir: Path,
    *,
    dataset: str = DEFAULT_DATASET,
    tier: str = "curated15",
    agent: str = "",
    model: str = "",
    host: str = "x570",
    repeats: int | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Read Harbor ``result.json`` (and per-trial fallbacks) and emit ``terminal-bench-v1`` JSON."""
    top_result = job_dir / "result.json"
    job_payload: dict[str, Any] = {}
    if top_result.is_file():
        parsed = json.loads(top_result.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            job_payload = parsed

    raw_trials = job_payload.get("trial_results")
    trials: list[dict[str, Any]] | None = None
    if not isinstance(raw_trials, list) or not raw_trials:
        collected: list[dict[str, Any]] = []
        for child in sorted(job_dir.glob("*/result.json")):
            try:
                item = json.loads(child.read_text(encoding="utf-8"))
            except OSError, ValueError:
                continue
            if isinstance(item, dict):
                collected.append(item)
        trials = collected

    return normalize_tb41_summary(
        job_payload,
        trials=trials,
        task_domains=TB41_CPU_TASKS,
        dataset=dataset,
        tier=tier,
        agent=agent,
        model=model,
        host=host,
        repeats=repeats,
        label=label,
        metadata={"job_dir": str(job_dir)},
    )


def save_tb41_to_history(payload: dict[str, Any], history_dir: Path) -> Path:
    """Atomically copy a ``terminal-bench-v1`` summary into ``<history_dir>/terminal_bench/``."""
    dest_dir = (
        history_dir
        if history_dir.name == "terminal_bench"
        else history_dir / "terminal_bench"
    )
    raw_label = str(payload.get("label") or "tb41")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_label).strip("_") or "tb41"
    ts = str(
        payload.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    ts_slug = re.sub(r"[^0-9A-Za-z]+", "-", ts).strip("-")
    return atomic_write_json(dest_dir / f"{slug}_{ts_slug}.json", payload)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for LAN-only Terminal-Bench 4.1 Harbor runs."""
    parser = argparse.ArgumentParser(
        description="Run LAN-only Terminal-Bench 4.1 CPU evaluations via Harbor v0.32.0 (--env podman)."
    )
    parser.add_argument("--tier", choices=TIER_CHOICES, default="curated15")
    parser.add_argument("--agent", choices=ALLOWED_AGENTS, default="terminus-2")
    parser.add_argument("--model", default="openai/local-llm")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--api-key-name", default=DEFAULT_API_KEY_NAME)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--jobs-dir", type=Path, default=DEFAULT_JOBS_DIR)
    parser.add_argument("--job-name", default=None)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--n-concurrent", type=int, default=None)
    parser.add_argument(
        "--agent-timeout-multiplier",
        "--timeout-multiplier",
        dest="agent_timeout_multiplier",
        type=float,
        default=DEFAULT_AGENT_TIMEOUT_MULTIPLIER,
        help="Multiplier for Harbor agent timeout (preserves full verifier timeout)",
    )
    parser.add_argument("--trial-id", default=None)
    parser.add_argument(
        "--extra-docker-compose",
        type=Path,
        default=DEFAULT_PI_COMPOSE_OVERLAY,
        help="Podman compose TLS/DNS overlay YAML for pi runs (auto-written if missing)",
    )
    parser.add_argument("--host", default="x570")
    parser.add_argument("--label", default="")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--save-to-history", type=Path, default=None)
    parser.add_argument("--harbor-bin", default="harbor")
    parser.add_argument(
        "--no-scope",
        action="store_true",
        help="Skip systemd-run --user --scope resource wrapper (for unit tests)",
    )
    parser.add_argument(
        "--allow-cloud",
        action="store_true",
        help="Explicitly override LAN-only guardrail for non-LAN endpoints/models",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print validated command and task count without executing Harbor",
    )
    parser.add_argument(
        "--summarize-only",
        type=Path,
        default=None,
        help="Summarize an existing Harbor job directory into terminal-bench-v1 JSON",
    )
    parser.add_argument(
        "--cleanup-dir",
        type=Path,
        default=None,
        help="Clean up a Harbor job directory via podman unshare rm -rf and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)

    if args.cleanup_dir is not None:
        cleanup_jobs_dir(args.cleanup_dir)
        print(f"Cleaned up {args.cleanup_dir}")
        return 0

    if args.summarize_only is not None:
        summary = summarize_harbor_job(
            args.summarize_only,
            dataset=args.dataset,
            tier=args.tier,
            agent=args.agent,
            model="" if args.agent == "oracle" else args.model,
            host=args.host,
            repeats=args.repeats,
            label=args.label,
        )
        if args.output is not None:
            atomic_write_json(args.output, summary)
        if args.save_to_history is not None:
            save_tb41_to_history(summary, args.save_to_history)
        print(
            f"Summarized TB4.1 [{summary['label']}]: "
            f"{summary['passed_trials']}/{summary['total_trials']} "
            f"({summary['pass_rate'] * 100:.1f}%)"
        )
        return 0

    job_name = (
        args.job_name
        or f"tb41-{args.tier}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    )
    cmd = build_harbor_command(
        tier=args.tier,
        agent=args.agent,
        model=None if args.agent == "oracle" else args.model,
        endpoint=args.endpoint,
        jobs_dir=args.jobs_dir,
        job_name=job_name,
        dataset=args.dataset,
        repeats=args.repeats,
        n_concurrent=args.n_concurrent,
        agent_timeout_multiplier=args.agent_timeout_multiplier,
        api_key_name=args.api_key_name,
        trial_id=args.trial_id,
        extra_docker_compose=args.extra_docker_compose,
        allow_cloud=args.allow_cloud,
        no_scope=args.no_scope,
        harbor_bin=args.harbor_bin,
    )

    if args.dry_run:
        print(json.dumps({"job_name": job_name, "command": cmd}, indent=2))
        return 0

    ensure_selinux_context(args.jobs_dir)
    if args.agent == "pi":
        ensure_pi_compose_overlay(args.extra_docker_compose)
    proc = subprocess.run(cmd, env=build_harbor_env(), check=False)
    job_dir = args.jobs_dir / job_name
    if job_dir.is_dir():
        summary = summarize_harbor_job(
            job_dir,
            dataset=args.dataset,
            tier=args.tier,
            agent=args.agent,
            model="" if args.agent == "oracle" else args.model,
            host=args.host,
            repeats=args.repeats,
            label=args.label,
        )
        out_path = args.output or (job_dir / "tb41_summary.json")
        atomic_write_json(out_path, summary)
        if args.save_to_history is not None:
            save_tb41_to_history(summary, args.save_to_history)
    return proc.returncode


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
