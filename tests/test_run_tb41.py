"""Unit tests for scripts/run_tb41.py (100% statement and branch coverage)."""

from __future__ import annotations

import json
import socket
import subprocess
from pathlib import Path
from typing import Any

import pytest

import utils
from core.schemas import TB41_SCHEMA_VERSION
from scripts import run_tb41 as tb


@pytest.fixture(autouse=True)
def _mock_offline_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep endpoint validation deterministic on hosted CI without LAN DNS."""

    def _fake_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        mapping = {
            "llm-routing.vendeuvre.lan": "192.168.0.35",
            "x570-llm.vendeuvre.lan": "192.168.0.35",
            "gx10-llm.vendeuvre.lan": "192.168.0.31",
            "openrouter.ai": "104.18.0.1",
            "192.168.0.31": "192.168.0.31",
            "8.8.8.8": "8.8.8.8",
        }
        ip = mapping.get(str(host).lower())
        if ip is None:  # pragma: no cover
            raise socket.gaierror("unmocked host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

    monkeypatch.setattr(utils.socket, "getaddrinfo", _fake_getaddrinfo)


def test_tiers_domains_and_dataset_validation() -> None:
    assert len(tb.TB41_CPU_TASKS) == 63
    assert len(tb.HEAVY7_TASKS) == 7
    assert len(tb.STANDARD56_TASKS) == 56
    assert len(tb.CURATED15_TASKS) == 15
    assert len(tb.SMOKE_TASKS) == 3

    # Curated 15 must span all 7 TB 4.1 domains and exclude all heavy7 tasks
    curated_domains = {tb.TB41_CPU_TASKS[t] for t in tb.CURATED15_TASKS}
    assert curated_domains == {
        "Hardware",
        "ML",
        "Media",
        "Operations",
        "Science",
        "Security",
        "Software",
    }
    assert set(tb.CURATED15_TASKS).isdisjoint(set(tb.HEAVY7_TASKS))

    assert len(tb.resolve_tier_tasks("smoke")) == 3
    assert len(tb.resolve_tier_tasks("curated15")) == 15
    assert len(tb.resolve_tier_tasks("standard56")) == 56
    assert len(tb.resolve_tier_tasks("heavy7")) == 7
    assert len(tb.resolve_tier_tasks("all")) == 63
    with pytest.raises(ValueError, match="Unknown tier"):
        tb.resolve_tier_tasks("invalid")

    assert tb.default_concurrency_for_tier("heavy7") == 2
    assert tb.default_concurrency_for_tier("smoke") == 3
    assert tb.default_concurrency_for_tier("curated15") == 6
    assert tb.default_concurrency_for_tier("standard56") == 6

    assert tb.validate_dataset(tb.DEFAULT_DATASET) == tb.DEFAULT_DATASET
    with pytest.raises(ValueError, match="cannot be empty"):
        tb.validate_dataset("  ")
    with pytest.raises(ValueError, match="non-CPU dataset"):
        tb.validate_dataset("terminal-bench/terminal-bench@4.1.0")
    with pytest.raises(ValueError, match="explicit version"):
        tb.validate_dataset("terminal-bench/terminal-bench-cpu-only")
    with pytest.raises(ValueError, match="explicit version"):
        tb.validate_dataset("terminal-bench/terminal-bench-cpu-only@")


def test_lan_guardrails_and_session_id() -> None:
    assert tb.is_lan_endpoint("https://llm-routing.vendeuvre.lan/v1") is True
    assert tb.is_lan_endpoint("http://localhost:5000/v1") is True
    assert tb.is_lan_endpoint("http://127.0.0.1:8087/v1") is True
    assert tb.is_lan_endpoint("http://192.168.0.31:8080/v1") is True
    assert tb.is_lan_endpoint("https://openrouter.ai/api/v1") is False
    assert tb.is_lan_endpoint("https://8.8.8.8/v1") is False

    assert tb.is_lan_model("openai/local-llm") is True
    assert tb.is_lan_model("litellm/x570-llm") is True
    assert tb.is_lan_model("custom/gx10-llm") is True
    assert tb.is_lan_model("route/lan-auto") is True
    assert tb.is_lan_model("  ") is False
    assert tb.is_lan_model("openrouter-auto") is False
    assert tb.is_lan_model("openai/route/auto") is False
    assert tb.is_lan_model("openai/gpt-6.2-sol") is False
    assert tb.is_lan_model("meta/muse-ember-1.1") is False

    # Oracle skips model/endpoint checks
    tb.enforce_lan_guardrails("https://openrouter.ai/api/v1", None, agent="oracle")
    # Valid LAN
    tb.enforce_lan_guardrails(
        "https://llm-routing.vendeuvre.lan/v1",
        "openai/local-llm",
        agent="terminus-2",
    )
    # Cloud override allowed when explicit
    tb.enforce_lan_guardrails(
        "https://openrouter.ai/api/v1",
        "openai/gpt-6.2-sol",
        agent="terminus-2",
        allow_cloud=True,
    )
    with pytest.raises(ValueError, match="--model is required"):
        tb.enforce_lan_guardrails(
            "https://llm-routing.vendeuvre.lan/v1", None, agent="terminus-2"
        )
    with pytest.raises(ValueError, match="non-LAN endpoint"):
        tb.enforce_lan_guardrails(
            "https://openrouter.ai/api/v1", "openai/local-llm", agent="terminus-2"
        )
    with pytest.raises(ValueError, match="non-LAN / cloud model"):
        tb.enforce_lan_guardrails(
            "https://llm-routing.vendeuvre.lan/v1",
            "openai/openrouter-auto",
            agent="terminus-2",
        )

    assert tb.make_trial_session_id("abc_1").startswith("tb41-abc_1")
    assert tb.make_trial_session_id("tb41-existing") == "tb41-existing"
    assert tb.make_trial_session_id("!!!").startswith("tb41-")
    assert tb.make_trial_session_id().startswith("tb41-")


def test_selinux_and_podman_unshare_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_dir = tmp_path / "jobs"

    # Already labeled container_file_t -> returns True without chcon
    monkeypatch.setattr(
        tb.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "stat" else None
    )
    monkeypatch.setattr(
        tb.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0],
            returncode=0,
            stdout="unconfined_u:object_r:container_file_t:s0\n",
            stderr="",
        ),
    )
    assert tb.ensure_selinux_context(jobs_dir) is True

    # Not container_file_t and chcon missing -> returns False
    monkeypatch.setattr(
        tb.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="user_home_t\n", stderr=""
        ),
    )
    assert tb.ensure_selinux_context(jobs_dir) is False

    # stat absent, chcon present and succeeds
    monkeypatch.setattr(
        tb.shutil, "which", lambda name: "/usr/bin/chcon" if name == "chcon" else None
    )
    monkeypatch.setattr(
        tb.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="", stderr=""
        ),
    )
    assert tb.ensure_selinux_context(jobs_dir) is True

    # chcon fails -> raises RuntimeError
    monkeypatch.setattr(
        tb.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=1, stdout="", stderr="denied"
        ),
    )
    with pytest.raises(RuntimeError, match="Failed to set SELinux"):
        tb.ensure_selinux_context(jobs_dir)

    # Cleanup guards
    with pytest.raises(ValueError, match="unsafe directory"):
        tb.cleanup_jobs_dir(Path("/"))
    with pytest.raises(ValueError, match="unsafe directory"):
        tb.cleanup_jobs_dir(Path.home())

    missing_dir = tmp_path / "does-not-exist"
    assert tb.cleanup_jobs_dir(missing_dir) is True

    # Cleanup via podman unshare success & failure
    victim = tmp_path / "victim"
    victim.mkdir()
    monkeypatch.setattr(
        tb.shutil, "which", lambda name: "/usr/bin/podman" if name == "podman" else None
    )
    monkeypatch.setattr(
        tb.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="", stderr=""
        ),
    )
    assert tb.cleanup_jobs_dir(victim) is True

    monkeypatch.setattr(
        tb.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=1, stdout="", stderr="busy"
        ),
    )
    with pytest.raises(RuntimeError, match="podman unshare cleanup failed"):
        tb.cleanup_jobs_dir(victim)

    # Fallback shutil.rmtree when podman absent
    monkeypatch.setattr(tb.shutil, "which", lambda name: None)
    assert tb.cleanup_jobs_dir(victim) is True
    assert not victim.exists()


def test_env_and_pi_compose_overlay_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca_file = tmp_path / "ca-bundle.crt"
    ca_file.write_text("CERT", encoding="utf-8")

    env_with_ca = tb.build_harbor_env({"EXISTING": "1"}, ca_bundle=ca_file)
    assert env_with_ca["EXISTING"] == "1"
    assert env_with_ca["PODMAN_COMPOSE_WARNING_LOGS"] == "false"
    assert env_with_ca["SSL_CERT_FILE"] == str(ca_file)
    assert env_with_ca["REQUESTS_CA_BUNDLE"] == str(ca_file)

    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    env_no_ca = tb.build_harbor_env(ca_bundle=tmp_path / "missing-ca.crt")
    assert env_no_ca["PODMAN_COMPOSE_WARNING_LOGS"] == "false"
    assert "SSL_CERT_FILE" not in env_no_ca
    assert "REQUESTS_CA_BUNDLE" not in env_no_ca

    # Auto-write missing pi compose overlay from reference YAML, then preserve existing
    overlay_target = tmp_path / "nested" / "tb41-lan-tls-overlay.yaml"
    created = tb.ensure_pi_compose_overlay(overlay_target)
    assert created == overlay_target
    assert overlay_target.is_file()
    content = overlay_target.read_text(encoding="utf-8")
    assert "llm-routing.vendeuvre.lan:host-gateway" in content
    assert "/mnt/DATA/boy/prod/haproxy/certs/ca-bundle.crt" in content
    assert "selinux: z" in content

    overlay_target.write_text("custom-overlay: true\n", encoding="utf-8")
    preserved = tb.ensure_pi_compose_overlay(overlay_target)
    assert preserved == overlay_target
    assert overlay_target.read_text(encoding="utf-8") == "custom-overlay: true\n"


def test_build_harbor_command_all_variants(tmp_path: Path) -> None:
    # Validation errors
    with pytest.raises(ValueError, match="Unsupported agent"):
        tb.build_harbor_command(
            tier="smoke",
            agent="bad",
            model="openai/local-llm",
            endpoint=tb.DEFAULT_ENDPOINT,
            jobs_dir=tmp_path,
            job_name="j1",
        )
    with pytest.raises(ValueError, match="repeats"):
        tb.build_harbor_command(
            tier="smoke",
            agent="oracle",
            model=None,
            endpoint=tb.DEFAULT_ENDPOINT,
            jobs_dir=tmp_path,
            job_name="j1",
            repeats=0,
        )
    with pytest.raises(ValueError, match="n_concurrent"):
        tb.build_harbor_command(
            tier="smoke",
            agent="oracle",
            model=None,
            endpoint=tb.DEFAULT_ENDPOINT,
            jobs_dir=tmp_path,
            job_name="j1",
            n_concurrent=0,
        )
    with pytest.raises(ValueError, match="agent_timeout_multiplier"):
        tb.build_harbor_command(
            tier="smoke",
            agent="oracle",
            model=None,
            endpoint=tb.DEFAULT_ENDPOINT,
            jobs_dir=tmp_path,
            job_name="j1",
            agent_timeout_multiplier=1.5,
        )

    # Terminus-2 scoped command with LAN-only headers, repeats=1 + explicit trial_id
    cmd_t2_single = tb.build_harbor_command(
        tier="curated15",
        agent="terminus-2",
        model="openai/local-llm",
        endpoint=tb.DEFAULT_ENDPOINT,
        jobs_dir=tmp_path,
        job_name="tb41-cur15",
        repeats=1,
        trial_id="t001",
    )
    assert cmd_t2_single[:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryHigh=70G" in cmd_t2_single and "MemoryMax=80G" in cmd_t2_single
    assert "CPUQuota=2400%" in cmd_t2_single
    assert "--env" in cmd_t2_single and "podman" in cmd_t2_single
    assert "--delete" in cmd_t2_single
    assert "--agent-timeout-multiplier" in cmd_t2_single
    assert "--timeout-multiplier" not in cmd_t2_single
    assert cmd_t2_single.count("-i") == 15
    assert "terminal-bench/batched-eval-parity" in cmd_t2_single
    assert 'session_id_headers=["x-session-id"]' in cmd_t2_single
    assert 'llm_call_kwargs={"extra_headers":{"X-Lan-Only":"true"}}' in cmd_t2_single
    assert "session_id=tb41-t001" in cmd_t2_single

    # Terminus-2 with repeats > 1 omits hardcoded session_id even if trial_id passed
    cmd_t2_multi = tb.build_harbor_command(
        tier="smoke",
        agent="terminus-2",
        model="openai/local-llm",
        endpoint=tb.DEFAULT_ENDPOINT,
        jobs_dir=tmp_path,
        job_name="tb41-multi",
        repeats=3,
        trial_id="t001",
        no_scope=True,
    )
    assert 'session_id_headers=["x-session-id"]' in cmd_t2_multi
    assert 'llm_call_kwargs={"extra_headers":{"X-Lan-Only":"true"}}' in cmd_t2_multi
    assert not any(part.startswith("session_id=tb41-") for part in cmd_t2_multi)

    # Terminus-2 without trial_id, without api_key_name, tier=all, allow_cloud=True, --no-scope
    cmd_all = tb.build_harbor_command(
        tier="all",
        agent="terminus-2",
        model="openai/gpt-6.2-sol",
        endpoint="https://openrouter.ai/api/v1",
        jobs_dir=tmp_path,
        job_name="tb41-all",
        api_key_name=None,
        allow_cloud=True,
        no_scope=True,
    )
    assert cmd_all[0] == "harbor"
    assert "-i" not in cmd_all
    assert "--api-key-name" not in cmd_all
    assert 'session_id_headers=["x-session-id"]' in cmd_all
    assert not any("X-Lan-Only" in part for part in cmd_all)
    assert not any(part.startswith("session_id=tb41-") for part in cmd_all)

    # Pi agent (LAN-only with compose overlay, context/output kwargs, CA env, no --ak config)
    overlay = tmp_path / "overlay.yaml"
    cmd_pi_lan = tb.build_harbor_command(
        tier="heavy7",
        agent="pi",
        model="openai/local-llm",
        endpoint=tb.DEFAULT_ENDPOINT,
        jobs_dir=tmp_path,
        job_name="tb41-pi",
        extra_docker_compose=overlay,
        no_scope=True,
    )
    assert "--extra-docker-compose" in cmd_pi_lan
    assert cmd_pi_lan[cmd_pi_lan.index("--extra-docker-compose") + 1] == str(overlay)
    assert "--api-format" in cmd_pi_lan and "openai_chat_completions" in cmd_pi_lan
    assert "context_window=1048576" in cmd_pi_lan
    assert "max_output_tokens=16384" in cmd_pi_lan
    assert "NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-bundle.crt" in cmd_pi_lan
    assert "SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt" in cmd_pi_lan
    assert not any(part.startswith("config=") for part in cmd_pi_lan)
    assert "-n" in cmd_pi_lan and cmd_pi_lan[cmd_pi_lan.index("-n") + 1] == "2"

    # Pi agent without extra_docker_compose
    cmd_pi_no_overlay = tb.build_harbor_command(
        tier="smoke",
        agent="pi",
        model="openai/gpt-6.2-sol",
        endpoint="https://openrouter.ai/api/v1",
        jobs_dir=tmp_path,
        job_name="tb41-pi-cloud",
        extra_docker_compose=None,
        allow_cloud=True,
        no_scope=True,
    )
    assert "--extra-docker-compose" not in cmd_pi_no_overlay

    # Oracle agent (no model/base-url/headers, prefixed smoke tasks)
    cmd_oracle = tb.build_harbor_command(
        tier="smoke",
        agent="oracle",
        model=None,
        endpoint=tb.DEFAULT_ENDPOINT,
        jobs_dir=tmp_path,
        job_name="tb41-oracle",
        no_scope=True,
    )
    assert "-m" not in cmd_oracle and "--base-url" not in cmd_oracle
    assert "terminal-bench/music-harmony" in cmd_oracle
    assert "--agent-timeout-multiplier" in cmd_oracle


def test_summarize_history_and_cli_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Summarize from top-level result.json with trial_results
    job_top = tmp_path / "job_top"
    job_top.mkdir()
    (job_top / "result.json").write_text(
        json.dumps(
            {
                "id": "job-1",
                "finished_at": "2027-01-01T14:00:00Z",
                "stats": {"n_completed_trials": 1, "n_errored_trials": 0},
                "trial_results": [
                    {
                        "task_name": "wal-recovery-ordering",
                        "verifier_result": {"rewards": {"reward": 1.0}},
                        "wall_s": 30.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    top_sum = tb.summarize_harbor_job(
        job_top, tier="smoke", agent="terminus-2", model="x570-llm"
    )
    assert top_sum["schema_version"] == TB41_SCHEMA_VERSION
    assert top_sum["by_domain"] == {
        "Software": {"passed": 1, "total": 1, "pass_rate": 1.0}
    }

    # Summarize falling back to child */result.json (incl. corrupt & non-dict child)
    job_child = tmp_path / "job_child"
    (job_child / "t1").mkdir(parents=True)
    (job_child / "t2").mkdir(parents=True)
    (job_child / "t3").mkdir(parents=True)
    (job_child / "result.json").write_text("[]", encoding="utf-8")
    (job_child / "t1" / "result.json").write_text(
        json.dumps(
            {
                "task_name": "terminal-bench/music-harmony",
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        ),
        encoding="utf-8",
    )
    (job_child / "t2" / "result.json").write_text("{bad", encoding="utf-8")
    (job_child / "t3" / "result.json").write_text("[1, 2]", encoding="utf-8")
    child_sum = tb.summarize_harbor_job(job_child, tier="smoke", agent="oracle")
    assert child_sum["total_trials"] == 1
    assert child_sum["model"] == ""
    assert child_sum["by_domain"]["Media"]["passed"] == 1

    # Missing top-level result.json
    empty_job = tmp_path / "job_empty"
    empty_job.mkdir()
    assert tb.summarize_harbor_job(empty_job)["total_trials"] == 0

    # History save helpers (both root dir and direct terminal_bench dir)
    hist_root = tmp_path / "history"
    saved1 = tb.save_tb41_to_history(top_sum, hist_root)
    assert saved1.parent == hist_root / "terminal_bench"
    saved2 = tb.save_tb41_to_history(
        {"label": "!!!", "timestamp": "2027-01-01T00:00:00Z"},
        hist_root / "terminal_bench",
    )
    assert saved2.name.startswith("tb41_")

    # CLI --cleanup-dir
    cleaned_calls: list[Path] = []

    def _fake_cleanup(p: Path) -> bool:
        cleaned_calls.append(p)
        return True

    monkeypatch.setattr(tb, "cleanup_jobs_dir", _fake_cleanup)
    assert tb.main(["--cleanup-dir", str(job_top)]) == 0
    assert cleaned_calls == [job_top]
    assert "Cleaned up" in capsys.readouterr().out

    # CLI --summarize-only (with and without --output / --save-to-history, plus --agent oracle)
    out_sum = tmp_path / "summary.json"
    assert (
        tb.main(
            [
                "--summarize-only",
                str(job_top),
                "--output",
                str(out_sum),
                "--save-to-history",
                str(hist_root),
            ]
        )
        == 0
    )
    assert out_sum.is_file()
    assert "Summarized TB4.1" in capsys.readouterr().out
    out_oracle_sum = tmp_path / "oracle_summary.json"
    assert (
        tb.main(
            [
                "--summarize-only",
                str(job_child),
                "--tier",
                "smoke",
                "--agent",
                "oracle",
                "--output",
                str(out_oracle_sum),
            ]
        )
        == 0
    )
    oracle_payload = json.loads(out_oracle_sum.read_text(encoding="utf-8"))
    assert oracle_payload["agent"] == "oracle"
    assert oracle_payload["model"] == ""
    assert oracle_payload["by_domain"] == {
        "Media": {"passed": 1, "total": 1, "pass_rate": 1.0}
    }
    capsys.readouterr()
    assert tb.main(["--summarize-only", str(job_top)]) == 0
    capsys.readouterr()

    # CLI --dry-run
    assert (
        tb.main(
            [
                "--tier",
                "smoke",
                "--agent",
                "terminus-2",
                "--model",
                "openai/local-llm",
                "--job-name",
                "dry-1",
                "--no-scope",
                "--dry-run",
            ]
        )
        == 0
    )
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["job_name"] == "dry-1" and dry_out["command"][0] == "harbor"

    # CLI full execution: job_dir created + summarized + saved to history + env verified
    jobs_root = tmp_path / "jobs_run"
    monkeypatch.setattr(tb, "ensure_selinux_context", lambda p: True)
    seen_envs: list[dict[str, str]] = []

    def _fake_harbor_run(cmd: list[str], **k: Any) -> subprocess.CompletedProcess[str]:
        seen_envs.append(dict(k.get("env") or {}))
        jname = cmd[cmd.index("--job-name") + 1]
        jdir = jobs_root / jname
        jdir.mkdir(parents=True, exist_ok=True)
        (jdir / "result.json").write_text(
            json.dumps(
                {
                    "trial_results": [
                        {
                            "task_name": "terminal-bench/music-harmony",
                            "verifier_result": {"rewards": {"reward": 1.0}},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(args=cmd, returncode=0)

    monkeypatch.setattr(tb.subprocess, "run", _fake_harbor_run)
    rc_ok = tb.main(
        [
            "--tier",
            "smoke",
            "--agent",
            "oracle",
            "--jobs-dir",
            str(jobs_root),
            "--job-name",
            "run-ok",
            "--save-to-history",
            str(hist_root),
            "--no-scope",
        ]
    )
    assert rc_ok == 0
    assert (jobs_root / "run-ok" / "tb41_summary.json").is_file()
    assert seen_envs[-1]["PODMAN_COMPOSE_WARNING_LOGS"] == "false"

    # Full pi run auto-creates overlay and summarizes with model preserved
    pi_overlay = tmp_path / "pi-auto-overlay.yaml"
    rc_pi = tb.main(
        [
            "--tier",
            "smoke",
            "--agent",
            "pi",
            "--model",
            "openai/local-llm",
            "--jobs-dir",
            str(jobs_root),
            "--job-name",
            "run-pi",
            "--extra-docker-compose",
            str(pi_overlay),
            "--no-scope",
        ]
    )
    assert rc_pi == 0
    assert pi_overlay.is_file()
    pi_summary = json.loads(
        (jobs_root / "run-pi" / "tb41_summary.json").read_text(encoding="utf-8")
    )
    assert pi_summary["agent"] == "pi" and pi_summary["model"] == "openai/local-llm"
    assert pi_summary["by_domain"] == {
        "Media": {"passed": 1, "total": 1, "pass_rate": 1.0}
    }

    # CLI full execution when Harbor fails before creating job_dir
    monkeypatch.setattr(
        tb.subprocess,
        "run",
        lambda cmd, **k: subprocess.CompletedProcess(args=cmd, returncode=2),
    )
    rc_fail = tb.main(
        [
            "--tier",
            "smoke",
            "--agent",
            "terminus-2",
            "--model",
            "openai/local-llm",
            "--jobs-dir",
            str(jobs_root),
            "--job-name",
            "run-missing-dir",
            "--no-scope",
        ]
    )
    assert rc_fail == 2
