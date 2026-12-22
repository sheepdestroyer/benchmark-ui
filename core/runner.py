"""Safe ``eval_candidate.py`` subprocess runner and host CLI recipe generator."""

from __future__ import annotations

import os
import queue
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from eval_candidate import PROFILES
from utils import redact_cli_args, validate_endpoint_url, validate_model_name


@dataclass(frozen=True)
class EvalRunConfig:
    """Validated parameters for an in-container ``eval_candidate.py`` invocation."""

    label: str
    endpoint: str
    model: str
    profile: str
    output_path: Path
    max_parallel: int = 8
    contexts: tuple[int, ...] = (4096, 16384, 65536)
    skip_vision: bool = False
    skip_mrcr: bool = False
    fixtures_dir: Path | None = None
    save_to_history_dir: Path | None = None
    api_key: str | None = None


def build_eval_command(
    cfg: EvalRunConfig,
    *,
    python_executable: str = sys.executable,
    script_dir: Path | None = None,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Validate config and build ``(cmd, display_cmd, env)`` without leaking secrets on argv."""
    label = cfg.label.strip()
    if not label:
        raise ValueError("Candidate label cannot be empty.")
    endpoint = validate_endpoint_url(cfg.endpoint, allow_private=True)
    model = validate_model_name(cfg.model)
    if cfg.profile not in PROFILES:
        raise ValueError(
            f"Invalid profile '{cfg.profile}'. Expected one of: {', '.join(sorted(PROFILES))}"
        )
    if cfg.max_parallel < 1 or cfg.max_parallel > 32:
        raise ValueError(
            f"max_parallel must be between 1 and 32, got {cfg.max_parallel}"
        )
    if not cfg.contexts or any(c <= 0 for c in cfg.contexts):
        raise ValueError("contexts must contain only positive integers")

    base_dir = script_dir or Path(__file__).resolve().parent.parent
    script_path = base_dir / "eval_candidate.py"
    cmd: list[str] = [
        python_executable,
        "-u",
        str(script_path),
        "--label",
        label,
        "--endpoint",
        endpoint,
        "--model",
        model,
        "--profile",
        cfg.profile,
        "--max-parallel",
        str(cfg.max_parallel),
        "--contexts",
        ",".join(str(c) for c in cfg.contexts),
        "--output",
        str(cfg.output_path),
    ]
    if cfg.fixtures_dir is not None:
        cmd.extend(["--fixtures-dir", str(cfg.fixtures_dir)])
    if cfg.skip_vision:
        cmd.append("--skip-vision")
    if cfg.skip_mrcr:
        cmd.append("--skip-mrcr")
    if cfg.save_to_history_dir is not None:
        cmd.extend(["--save-to-history", str(cfg.save_to_history_dir)])

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if cfg.api_key and cfg.api_key.strip():
        env["API_KEY"] = cfg.api_key.strip()

    return cmd, redact_cli_args(cmd), env


def launch_eval_process(
    cfg: EvalRunConfig,
    *,
    python_executable: str = sys.executable,
    script_dir: Path | None = None,
) -> tuple[subprocess.Popen[str], list[str]]:
    """Spawn ``eval_candidate.py`` with merged stdout/stderr line buffering."""
    cmd, display_cmd, env = build_eval_command(
        cfg, python_executable=python_executable, script_dir=script_dir
    )
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    return proc, display_cmd


def enqueue_stream(stream: IO[str], out_queue: queue.Queue[str]) -> None:
    """Drain lines from a subprocess stream into a queue and always close the stream."""
    try:
        for line in iter(stream.readline, ""):
            out_queue.put(line)
    finally:
        stream.close()


def cancel_process(proc: subprocess.Popen[str], *, grace_timeout: float = 3.0) -> None:
    """Gracefully terminate a single child process PID (never killing by process name)."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace_timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=grace_timeout)


def generate_cli_recipes(
    *,
    endpoint: str = "https://x570-llm.vendeuvre.lan",
    router_url: str = "https://llm-routing.vendeuvre.lan",
    model: str = "x570-llm",
    profile: str = "glimmer",
    label: str = "x570-candidate",
) -> dict[str, str]:
    """Generate copy-pasteable host CLI commands for heavy / containerized benchmarks."""
    q_ep = shlex.quote(endpoint)
    q_router = shlex.quote(router_url)
    q_model = shlex.quote(model)
    q_prof = shlex.quote(profile)
    q_label = shlex.quote(label)

    return {
        "eval_candidate": (
            f"python3 ~/dev/benchmark-ui/eval_candidate.py \\\n"
            f"  --label {q_label} --endpoint {q_ep} --model {q_model} \\\n"
            f"  --profile {q_prof} --max-parallel 8 --contexts 4096,16384,65536 \\\n"
            f"  --save-to-history /mnt/DATA/boy/prod/benchmark-ui/data/history \\\n"
            f"  --output benchmark_results/{label}.json"
        ),
        "homelab_harness_bench": (
            f"python3 ~/dev/benchmark-ui/homelab_harness_bench.py \\\n"
            f"  --tasks all --harnesses pi,hermes,freehand,goose \\\n"
            f"  --model {q_model} --repeats 3 \\\n"
            f"  --output-dir benchmark_results/homelab_harness"
        ),
        "spillover_bench": (
            f"python3 ~/dev/benchmark-ui/spillover_bench.py \\\n"
            f"  --endpoint {q_router} --model local-llm \\\n"
            f"  --thresholds 1,2,3,4,8 --concurrencies 1,2,4,6,8 \\\n"
            f"  --output /mnt/DATA/boy/prod/benchmark-ui/data/snapshots/routing/spillover_latest.json"
        ),
        "ssim_calibration": (
            "python3 ~/dev/Switchyard/ssim/cache_sweep.py --sessions exported_langfuse_sessions.json\n"
            "ssim evaluate --baseline paired_baselines.json --cutoffs 0.55,0.60,0.65,0.70,0.75,0.80,0.85"
        ),
        "sync_routing_snapshot": (
            "python3 ~/dev/benchmark-ui/scripts/sync_routing_snapshot.py \\\n"
            "  --snapshots-dir /mnt/DATA/boy/prod/benchmark-ui/data/snapshots"
        ),
    }
