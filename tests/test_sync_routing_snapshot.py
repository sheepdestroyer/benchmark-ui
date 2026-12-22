"""Unit tests for scripts/sync_routing_snapshot.py (100% branch coverage)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from scripts import sync_routing_snapshot as srs


def test_load_env_file_and_pareto_export(tmp_path: Path) -> None:
    assert srs.load_env_file(tmp_path / "missing.env") == {}
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n\nBADLINE\nLANGFUSE_HOST="https://langfuse.vendeuvre.lan"\nLANGFUSE_READ_PUBLIC_KEY=pk\n',
        encoding="utf-8",
    )
    parsed = srs.load_env_file(env_file)
    assert parsed == {
        "LANGFUSE_HOST": "https://langfuse.vendeuvre.lan",
        "LANGFUSE_READ_PUBLIC_KEY": "pk",
    }

    assert srs.export_pareto_snapshot(tmp_path / "missing.json") is None
    list_aaii = tmp_path / "list.json"
    list_aaii.write_text("[1, 2]", encoding="utf-8")
    assert srs.export_pareto_snapshot(list_aaii) is None

    aaii = tmp_path / "aaii.json"
    aaii.write_text(
        json.dumps(
            {
                "scores": {"meta/muse-ember-1.1": 37.0},
                "index_total_cost_usd": {"meta/muse-ember-1.1": 73.64},
            }
        ),
        encoding="utf-8",
    )
    snap = srs.export_pareto_snapshot(aaii)
    assert snap is not None
    assert snap["schema_version"] == "routing-snapshot-v2"
    assert snap["kind"] == "pareto_frontier"


def test_export_spend_logs_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"model_group": "x570-llm", "calls": 50, "usd": 0.0, "lan_only_cloud_leaks": 0}
    ]
    monkeypatch.setattr(
        srs.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout=json.dumps(rows), stderr=""
        ),
    )
    ok = srs.export_spend_logs(days=7)
    assert ok["available"] is True and ok["summary"]["total_calls"] == 50

    # Empty SQL result -> null/empty stdout
    monkeypatch.setattr(
        srs.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="", stderr=""
        ),
    )
    empty = srs.export_spend_logs()
    assert empty["available"] is True and empty["rows"] == []

    # Non-list JSON output (e.g. SQL null)
    monkeypatch.setattr(
        srs.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="null", stderr=""
        ),
    )
    null_res = srs.export_spend_logs()
    assert null_res["available"] is True and null_res["rows"] == []

    # Non-zero exit
    monkeypatch.setattr(
        srs.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=1, stdout="", stderr="container stopped"
        ),
    )
    fail = srs.export_spend_logs()
    assert fail["available"] is False and "container stopped" in str(fail["error"])

    # Subprocess exception
    monkeypatch.setattr(
        srs.subprocess, "run", MagicMock(side_effect=OSError("podman missing"))
    )
    exc = srs.export_spend_logs()
    assert exc["available"] is False and "podman missing" in str(exc["error"])


def test_copy_relabel_sync_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    extra_src = tmp_path / "extra_eval.json"
    extra_src.write_text('{"label": "e", "speed": {}}', encoding="utf-8")
    copied = srs.copy_extra_artifacts(
        [extra_src, tmp_path / "missing.json"], tmp_path / "dest"
    )
    assert len(copied) == 1

    # chcon absent vs present
    monkeypatch.setattr(srs.shutil, "which", lambda name: None)
    assert srs.relabel_selinux(tmp_path) is False
    monkeypatch.setattr(srs.shutil, "which", lambda name: "/usr/bin/chcon")
    monkeypatch.setattr(
        srs.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="", stderr=""
        ),
    )
    assert srs.relabel_selinux(tmp_path) is True

    # Full sync via CLI main (with aaii present and absent)
    aaii = tmp_path / "aaii.json"
    aaii.write_text(
        json.dumps({"scores": {"m": 37}, "index_total_cost_usd": {"m": 73.6}}),
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("LANGFUSE_WEB_PORT=3001\n", encoding="utf-8")

    monkeypatch.setattr(
        srs,
        "export_spend_logs",
        lambda **k: {
            "schema_version": "routing-snapshot-v2",
            "kind": "spend_logs",
            "available": True,
        },
    )
    monkeypatch.setattr(
        srs,
        "fetch_langfuse_summary",
        lambda **k: {"available": True, "observations_count": 3},
    )
    snap_dir = tmp_path / "snaps"
    rc = srs.main(
        [
            "--snapshots-dir",
            str(snap_dir),
            "--env-file",
            str(env_file),
            "--aaii-path",
            str(aaii),
            "--import-eval",
            str(extra_src),
        ]
    )
    assert rc == 0
    assert "Synced 4 snapshot(s)" in capsys.readouterr().out
    assert (snap_dir / "routing" / "spend_logs_latest.json").is_file()
    assert (snap_dir / "routing" / "pareto_frontier_latest.json").is_file()
    assert (snap_dir / "routing" / "scorecard_latest.json").is_file()
    assert (snap_dir / "evals" / "extra_eval.json").is_file()

    # Sync without aaii file
    report_no_aaii = srs.sync_snapshots(
        snapshots_dir=tmp_path / "snaps2",
        env_file=env_file,
        aaii_path=tmp_path / "no_aaii.json",
    )
    assert len(report_no_aaii["written"]) == 2
