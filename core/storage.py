"""Artifact storage discovery, atomic persistence, and validated JSON import."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.schemas import (
    EvalCandidateRecord,
    HarnessBenchRecord,
    LegacyRunRecord,
    RoutingSnapshotRecord,
    TerminalBenchRecord,
    detect_artifact_kind,
    load_eval_candidate,
    load_harness_bench,
    load_legacy_run,
    load_routing_snapshot,
    load_terminal_bench,
)

SUBDIRS = ("evals", "harness", "terminal_bench", "routing")
IMPORT_SUBDIR_MAP = {
    "eval": "evals",
    "harness": "harness",
    "terminal_bench": "terminal_bench",
    "routing": "routing",
}


@dataclass(frozen=True)
class StorageRoots:
    """Host/container directory pair for writable history and read-only snapshots."""

    history_dir: Path
    snapshots_dir: Path


@dataclass
class ArtifactRegistry:
    """Unified in-memory index of all discovered benchmark & routing artifacts."""

    evals: list[EvalCandidateRecord] = field(default_factory=list)
    harnesses: list[HarnessBenchRecord] = field(default_factory=list)
    terminal_bench: list[TerminalBenchRecord] = field(default_factory=list)
    routing: list[RoutingSnapshotRecord] = field(default_factory=list)
    legacy: list[LegacyRunRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def latest_routing(self, kind: str) -> RoutingSnapshotRecord | None:
        """Return the newest routing snapshot matching ``kind`` (or ``None``)."""
        for item in self.routing:
            if item.kind == kind:
                return item
        return None


def resolve_storage_roots() -> StorageRoots:
    """Resolve history and snapshot directories from env vars or container/dev defaults."""
    hist_env = os.environ.get("BENCHMARK_HISTORY_DIR", "").strip()
    snap_env = os.environ.get("BENCHMARK_SNAPSHOTS_DIR", "").strip()
    default_hist = (
        Path("/app/history") if Path("/app/history").is_dir() else Path("history")
    )
    default_snap = (
        Path("/app/snapshots") if Path("/app/snapshots").is_dir() else Path("snapshots")
    )
    return StorageRoots(
        history_dir=Path(hist_env) if hist_env else default_hist,
        snapshots_dir=Path(snap_env) if snap_env else default_snap,
    )


def atomic_write_json(path: Path, payload: Any, *, mode: int | None = None) -> Path:
    """Atomically write JSON to ``path`` via temporary sibling file and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if mode is not None:
        os.chmod(tmp_path, mode)
    os.replace(tmp_path, path)
    return path


def _iter_json_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix == ".json" and not p.name.startswith(".")
    )


def _load_json_dict(path: Path, warnings: list[str]) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        warnings.append(f"Skipped unreadable JSON {path.name}: {exc}")
        return None
    if not isinstance(raw, dict):
        warnings.append(f"Skipped non-object JSON {path.name}")
        return None
    return raw


def scan_artifacts(roots: StorageRoots) -> ArtifactRegistry:
    """Scan ``{history,snapshots}/{evals,harness,terminal_bench,routing}`` and legacy ``history/run_*.json``."""
    registry = ArtifactRegistry()

    for tier, root in (
        ("history", roots.history_dir),
        ("snapshot", roots.snapshots_dir),
    ):
        for sub in SUBDIRS:
            for path in _iter_json_files(root / sub):
                data = _load_json_dict(path, registry.warnings)
                if data is None:
                    continue
                kind = detect_artifact_kind(data)
                try:
                    if kind == "eval":
                        registry.evals.append(
                            load_eval_candidate(
                                data, source_path=str(path), source_tier=tier
                            )
                        )
                    elif kind == "harness":
                        registry.harnesses.append(
                            load_harness_bench(
                                data, source_path=str(path), source_tier=tier
                            )
                        )
                    elif kind == "terminal_bench":
                        registry.terminal_bench.append(
                            load_terminal_bench(
                                data, source_path=str(path), source_tier=tier
                            )
                        )
                    elif kind == "routing":
                        registry.routing.append(
                            load_routing_snapshot(
                                data, source_path=str(path), source_tier=tier
                            )
                        )
                    else:
                        registry.warnings.append(
                            f"Ignored unrecognized JSON in {sub}/{path.name}"
                        )
                except ValueError as exc:
                    registry.warnings.append(f"Invalid artifact {path.name}: {exc}")

    # Read-only legacy archive (history/run_*.json)
    for path in _iter_json_files(roots.history_dir):
        if not path.name.startswith("run_"):
            continue
        data = _load_json_dict(path, registry.warnings)
        if data is None:
            continue
        try:
            registry.legacy.append(
                load_legacy_run(data, filename=path.name, source_path=str(path))
            )
        except ValueError as exc:
            registry.warnings.append(f"Invalid legacy run {path.name}: {exc}")

    registry.evals.sort(key=lambda r: (r.timestamp, r.label), reverse=True)
    registry.harnesses.sort(key=lambda r: (r.timestamp, r.label), reverse=True)
    registry.terminal_bench.sort(key=lambda r: (r.timestamp, r.label), reverse=True)
    registry.routing.sort(key=lambda r: (r.timestamp, r.label), reverse=True)
    registry.legacy.sort(key=lambda r: (r.timestamp, r.filename), reverse=True)
    return registry


def import_json_artifact(
    raw_bytes: bytes,
    filename: str,
    roots: StorageRoots,
) -> tuple[str, Path]:
    """Validate and atomically import a dropped JSON file into ``history/{evals,harness,terminal_bench,routing}/``."""
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON upload: {exc}") from exc

    kind = detect_artifact_kind(data)
    if kind not in IMPORT_SUBDIR_MAP:
        raise ValueError(
            "Uploaded JSON is not a supported eval, harness, terminal_bench, or routing snapshot artifact."
        )
    # Run strict schema loader before persisting
    if kind == "eval":
        load_eval_candidate(data)
    elif kind == "harness":
        load_harness_bench(data)
    elif kind == "terminal_bench":
        load_terminal_bench(data)
    else:
        load_routing_snapshot(data)

    stem = Path(filename).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem).strip("._-") or f"import_{kind}"
    dest = roots.history_dir / IMPORT_SUBDIR_MAP[kind] / f"{safe_stem}.json"
    atomic_write_json(dest, data)
    return kind, dest
