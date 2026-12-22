#!/usr/bin/env python3
"""Host-side snapshot exporter for Benchmark UI v2 (``/app/snapshots:ro,z``).

Exports:
  1. ``LiteLLM_SpendLogs`` 7-day breakdown + zero-leak audit from PostgreSQL
     -> ``<snapshots-dir>/routing/spend_logs_latest.json``
  2. AA v5.1 real-cost Pareto dataset (``aaii_paid_scores.json``)
     -> ``<snapshots-dir>/routing/pareto_frontier_latest.json``
  3. Read-only Langfuse + Raven-1/Hindsight scorecard
     -> ``<snapshots-dir>/routing/scorecard_latest.json``
  4. Optional copies of host eval/harness/routing JSON files into
     ``<snapshots-dir>/{evals,harness,routing}/``

Enforces ``chcon -R -t container_file_t`` (AGENTS.md SEL4) so the SELinux-confined
``production-benchmark-ui`` container can read every exported snapshot cleanly.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from core.routing_analytics import aggregate_spend_logs, parse_aaii_pareto_dataset
from core.routing_client import fetch_langfuse_summary
from core.schemas import ROUTING_SCHEMA_VERSION
from core.storage import atomic_write_json

DEFAULT_SNAPSHOTS_DIR = Path("/mnt/DATA/boy/prod/benchmark-ui/data/snapshots")
DEFAULT_ENV_FILE = Path("/mnt/DATA/boy/prod/LLM-Routing/.env")
DEFAULT_AAII_PATH = Path("/mnt/DATA/boy/prod/LLM-Routing/router/aaii_paid_scores.json")
DEFAULT_POSTGRES_CONTAINER = "prod-router-pod-postgres-db"

SPEND_LOGS_SQL = """
SELECT json_agg(t) FROM (
  SELECT
    COALESCE(NULLIF(model_group, ''), model, 'unknown') AS model_group,
    COUNT(*)::int AS calls,
    ROUND(COALESCE(SUM(spend), 0)::numeric, 6)::float AS usd,
    COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
    COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
    SUM(
      CASE
        WHEN COALESCE(metadata::text, '') ILIKE '%lan_only%'
         AND COALESCE(NULLIF(model_group, ''), model, '') NOT LIKE 'local-%'
         AND COALESCE(NULLIF(model_group, ''), model, '') NOT LIKE 'x570-%'
         AND COALESCE(NULLIF(model_group, ''), model, '') NOT LIKE 'gx10-%'
        THEN 1 ELSE 0
      END
    )::int AS lan_only_cloud_leaks
  FROM "LiteLLM_SpendLogs"
  WHERE "startTime" >= NOW() - INTERVAL '{days} days'
  GROUP BY 1
  ORDER BY usd DESC, calls DESC
) t;
""".strip()


def load_env_file(path: Path) -> dict[str, str]:
    """Read key=value entries from a dotenv file without printing secret values."""
    if not path.is_file():
        return {}
    result: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        result[key.strip()] = value.strip().strip('"').strip("'")
    return result


def export_spend_logs(
    *,
    postgres_container: str = DEFAULT_POSTGRES_CONTAINER,
    days: int = 7,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Query PostgreSQL ``LiteLLM_SpendLogs`` via ``podman exec psql`` (fail-open)."""
    sql = SPEND_LOGS_SQL.format(days=max(1, int(days)))
    cmd = [
        "podman",
        "exec",
        "-u",
        "postgres",
        postgres_container,
        "psql",
        "-d",
        "postgres",
        "-t",
        "-A",
        "-c",
        sql,
    ]
    rows: list[dict[str, Any]] = []
    available = False
    error: str | None = None
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        if proc.returncode == 0:
            raw_out = proc.stdout.strip()
            parsed = json.loads(raw_out) if raw_out else []
            if isinstance(parsed, list):
                rows = [r for r in parsed if isinstance(r, dict)]
            available = True
        else:
            error = proc.stderr.strip() or f"psql exited with {proc.returncode}"
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        error = str(exc)

    summary = aggregate_spend_logs(rows)
    return {
        "schema_version": ROUTING_SCHEMA_VERSION,
        "kind": "spend_logs",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "window_days": max(1, int(days)),
        "available": available,
        "error": error,
        "rows": rows,
        "summary": summary,
    }


def export_pareto_snapshot(aaii_path: Path) -> dict[str, Any] | None:
    """Load ``aaii_paid_scores.json`` and wrap it as a ``routing-snapshot-v2`` payload."""
    if not aaii_path.is_file():
        return None
    raw = json.loads(aaii_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    dataset = parse_aaii_pareto_dataset(raw)
    return {
        **raw,
        "schema_version": ROUTING_SCHEMA_VERSION,
        "kind": "pareto_frontier",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pareto_summary": dataset,
    }


def export_langfuse_scorecard(
    env_vars: dict[str, str], *, hours: int = 168
) -> dict[str, Any]:
    """Export read-only Langfuse + Raven-1/Hindsight summary as a routing snapshot."""
    host = (
        env_vars.get("LANGFUSE_HOST")
        or f"http://127.0.0.1:{env_vars.get('LANGFUSE_WEB_PORT', '3001')}"
    )
    summary = fetch_langfuse_summary(
        host=host,
        public_key=env_vars.get("LANGFUSE_READ_PUBLIC_KEY"),
        secret_key=env_vars.get("LANGFUSE_READ_SECRET_KEY"),
        hours=hours,
    )
    return {
        "schema_version": ROUTING_SCHEMA_VERSION,
        "kind": "scorecard",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **summary,
    }


def copy_extra_artifacts(sources: list[Path], dest_dir: Path) -> list[Path]:
    """Copy validated JSON artifacts into a target snapshot subdirectory atomically."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for src in sources:
        if not src.is_file():
            continue
        data = json.loads(src.read_text(encoding="utf-8"))
        dest = dest_dir / src.name
        atomic_write_json(dest, data)
        copied.append(dest)
    return copied


def relabel_selinux(target_dir: Path) -> bool:
    """Apply ``chcon -R -t container_file_t`` on ``target_dir`` when ``chcon`` is available."""
    chcon_bin = shutil.which("chcon")
    if not chcon_bin:
        return False
    proc = subprocess.run(
        [chcon_bin, "-R", "-t", "container_file_t", str(target_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def sync_snapshots(
    *,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    env_file: Path = DEFAULT_ENV_FILE,
    aaii_path: Path = DEFAULT_AAII_PATH,
    postgres_container: str = DEFAULT_POSTGRES_CONTAINER,
    spend_days: int = 7,
    langfuse_hours: int = 168,
    extra_evals: list[Path] | None = None,
    extra_harnesses: list[Path] | None = None,
    extra_routing: list[Path] | None = None,
) -> dict[str, Any]:
    """Run the full host snapshot sync and enforce SELinux ``container_file_t`` labeling."""
    for sub in ("evals", "harness", "routing"):
        (snapshots_dir / sub).mkdir(parents=True, exist_ok=True)

    routing_dir = snapshots_dir / "routing"
    written: list[str] = []

    spend_payload = export_spend_logs(
        postgres_container=postgres_container, days=spend_days
    )
    spend_dest = atomic_write_json(
        routing_dir / "spend_logs_latest.json", spend_payload
    )
    written.append(str(spend_dest))

    pareto_payload = export_pareto_snapshot(aaii_path)
    if pareto_payload is not None:
        pareto_dest = atomic_write_json(
            routing_dir / "pareto_frontier_latest.json", pareto_payload
        )
        written.append(str(pareto_dest))

    env_vars = load_env_file(env_file)
    scorecard_payload = export_langfuse_scorecard(env_vars, hours=langfuse_hours)
    scorecard_dest = atomic_write_json(
        routing_dir / "scorecard_latest.json", scorecard_payload
    )
    written.append(str(scorecard_dest))

    for sub, items in (
        ("evals", extra_evals or []),
        ("harness", extra_harnesses or []),
        ("routing", extra_routing or []),
    ):
        for path in copy_extra_artifacts(items, snapshots_dir / sub):
            written.append(str(path))

    relabeled = relabel_selinux(snapshots_dir)
    return {
        "snapshots_dir": str(snapshots_dir),
        "written": written,
        "selinux_relabeled": relabeled,
        "spend_available": spend_payload["available"],
        "scorecard_available": scorecard_payload["available"],
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for host snapshot sync."""
    parser = argparse.ArgumentParser(
        description="Export routing, Pareto, SpendLogs, and Langfuse snapshots for Benchmark UI v2."
    )
    parser.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--aaii-path", type=Path, default=DEFAULT_AAII_PATH)
    parser.add_argument("--postgres-container", default=DEFAULT_POSTGRES_CONTAINER)
    parser.add_argument("--spend-days", type=int, default=7)
    parser.add_argument("--langfuse-hours", type=int, default=168)
    parser.add_argument("--import-eval", action="append", default=[], type=Path)
    parser.add_argument("--import-harness", action="append", default=[], type=Path)
    parser.add_argument("--import-routing", action="append", default=[], type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    report = sync_snapshots(
        snapshots_dir=args.snapshots_dir,
        env_file=args.env_file,
        aaii_path=args.aaii_path,
        postgres_container=args.postgres_container,
        spend_days=args.spend_days,
        langfuse_hours=args.langfuse_hours,
        extra_evals=args.import_eval,
        extra_harnesses=args.import_harness,
        extra_routing=args.import_routing,
    )
    print(
        f"Synced {len(report['written'])} snapshot(s) into {report['snapshots_dir']} "
        f"(spend={report['spend_available']}, scorecard={report['scorecard_available']}, "
        f"selinux={report['selinux_relabeled']})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
