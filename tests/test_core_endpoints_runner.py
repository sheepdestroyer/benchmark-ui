"""Unit tests for core/endpoints.py and core/runner.py (100% branch coverage)."""

from __future__ import annotations

import io
import json
import queue
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from core import endpoints as ep_mod
from core import runner as run_mod


def test_endpoints_crud_and_defaults(tmp_path: Path) -> None:
    ep_file = tmp_path / "endpoints.json"

    # Missing, corrupt, non-list, and empty-after-filter all return canonical defaults
    defaults = ep_mod.load_endpoints(ep_file)
    assert [d["name"] for d in defaults] == [
        "x570-llm",
        "gx10-llm",
        "LLM-Routing",
        "llama-router",
    ]
    assert defaults[0]["url"] == "https://x570-llm.vendeuvre.lan"

    ep_file.write_text("{bad", encoding="utf-8")
    assert len(ep_mod.load_endpoints(ep_file)) == 4
    ep_file.write_text('{"not": "a list"}', encoding="utf-8")
    assert len(ep_mod.load_endpoints(ep_file)) == 4
    ep_file.write_text(json.dumps(["bad", {"name": "", "url": ""}]), encoding="utf-8")
    assert len(ep_mod.load_endpoints(ep_file)) == 4

    # Save with SSRF check + 0600 perms
    saved = ep_mod.save_endpoints(
        ep_file,
        [{"name": "local", "url": "http://127.0.0.1:8087/", "api_key": " k1 "}],
    )
    assert saved == ep_file
    assert (ep_file.stat().st_mode & 0o777) == 0o600
    assert ep_mod.load_endpoints(ep_file) == [
        {"name": "local", "url": "http://127.0.0.1:8087", "api_key": "k1"}
    ]

    # Validation errors on save / upsert
    with pytest.raises(ValueError, match="cannot be empty"):
        ep_mod.save_endpoints(ep_file, [{"name": " ", "url": "http://127.0.0.1:8087"}])
    with pytest.raises(ValueError, match="Forbidden IP"):
        ep_mod.save_endpoints(
            ep_file, [{"name": "meta", "url": "http://169.254.169.254"}]
        )
    with pytest.raises(ValueError, match="cannot be empty"):
        ep_mod.upsert_endpoint(ep_file, "  ", "http://127.0.0.1:8087")

    # Upsert update + insert + delete
    after_update = ep_mod.upsert_endpoint(
        ep_file, "local", "http://127.0.0.1:8083/", "k2"
    )
    assert after_update == [
        {"name": "local", "url": "http://127.0.0.1:8083", "api_key": "k2"}
    ]
    after_insert = ep_mod.upsert_endpoint(
        ep_file, "gx10", "http://192.168.0.31:8080", ""
    )
    assert len(after_insert) == 2
    after_delete = ep_mod.delete_endpoint(ep_file, "local")
    assert [x["name"] for x in after_delete] == ["gx10"]


def test_probe_endpoint_models(monkeypatch: pytest.MonkeyPatch) -> None:
    bad_url = ep_mod.probe_endpoint_models("ftp://bad")
    assert bad_url["online"] is False and bad_url["error"]

    ok_resp = MagicMock(raise_for_status=MagicMock())
    ok_resp.json.return_value = {
        "data": [{"id": "x570-llm"}, {"no_id": True}, "str", {"id": "x570-llm-vl"}]
    }
    monkeypatch.setattr(ep_mod.requests, "get", lambda *a, **k: ok_resp)
    res = ep_mod.probe_endpoint_models("http://127.0.0.1:8087/", api_key="tok")
    assert res == {"online": True, "models": ["x570-llm", "x570-llm-vl"], "error": None}

    non_dict = MagicMock(raise_for_status=MagicMock())
    non_dict.json.return_value = ["unexpected"]
    monkeypatch.setattr(ep_mod.requests, "get", lambda *a, **k: non_dict)
    res_nd = ep_mod.probe_endpoint_models("http://127.0.0.1:8087")
    assert res_nd == {"online": True, "models": [], "error": None}

    monkeypatch.setattr(
        ep_mod.requests, "get", MagicMock(side_effect=requests.RequestException("down"))
    )
    res_err = ep_mod.probe_endpoint_models("http://127.0.0.1:8087")
    assert res_err["online"] is False and "down" in str(res_err["error"])


def test_runner_command_launch_stream_cancel_and_recipes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = run_mod.EvalRunConfig(
        label="x570-test",
        endpoint="http://127.0.0.1:8087",
        model="x570-llm",
        profile="glimmer",
        output_path=tmp_path / "out.json",
        max_parallel=8,
        contexts=(4096, 65536),
        skip_vision=True,
        skip_mrcr=True,
        fixtures_dir=tmp_path / "fx",
        save_to_history_dir=tmp_path / "history",
        api_key=" secret-key ",
    )
    cmd, display, env = run_mod.build_eval_command(cfg, script_dir=tmp_path)
    assert "--skip-vision" in cmd and "--skip-mrcr" in cmd
    assert "--fixtures-dir" in cmd and "--save-to-history" in cmd
    assert "secret-key" not in " ".join(cmd)
    assert display == cmd
    assert env["API_KEY"] == "secret-key"

    minimal_cfg = run_mod.EvalRunConfig(
        label="min",
        endpoint="http://127.0.0.1:8087",
        model="x570-llm",
        profile="qwen",
        output_path=tmp_path / "min.json",
    )
    min_cmd, _, min_env = run_mod.build_eval_command(minimal_cfg)
    assert "--skip-vision" not in min_cmd
    assert "--fixtures-dir" not in min_cmd

    # Validation errors
    with pytest.raises(ValueError, match="label"):
        run_mod.build_eval_command(
            run_mod.EvalRunConfig(
                "", "http://127.0.0.1:8087", "m", "glimmer", tmp_path / "o.json"
            )
        )
    with pytest.raises(ValueError, match="Invalid profile"):
        run_mod.build_eval_command(
            run_mod.EvalRunConfig(
                "x", "http://127.0.0.1:8087", "m", "badprof", tmp_path / "o.json"
            )
        )
    with pytest.raises(ValueError, match="max_parallel"):
        run_mod.build_eval_command(
            run_mod.EvalRunConfig(
                "x",
                "http://127.0.0.1:8087",
                "m",
                "glimmer",
                tmp_path / "o.json",
                max_parallel=0,
            )
        )
    with pytest.raises(ValueError, match="contexts"):
        run_mod.build_eval_command(
            run_mod.EvalRunConfig(
                "x",
                "http://127.0.0.1:8087",
                "m",
                "glimmer",
                tmp_path / "o.json",
                contexts=(),
            )
        )

    # Launch process
    fake_proc = MagicMock()
    monkeypatch.setattr(run_mod.subprocess, "Popen", lambda *a, **k: fake_proc)
    proc, disp = run_mod.launch_eval_process(minimal_cfg)
    assert proc is fake_proc and "--label" in disp

    # Stream enqueue
    q: queue.Queue[str] = queue.Queue()
    stream = io.StringIO("line1\nline2\n")
    run_mod.enqueue_stream(stream, q)
    assert stream.closed
    assert [q.get(), q.get()] == ["line1\n", "line2\n"]

    # Cancel already finished, graceful terminate, and escalate to kill
    done_proc = MagicMock()
    done_proc.poll.return_value = 0
    run_mod.cancel_process(done_proc)
    done_proc.terminate.assert_not_called()

    grace_proc = MagicMock()
    grace_proc.poll.return_value = None
    run_mod.cancel_process(grace_proc)
    grace_proc.terminate.assert_called_once()
    grace_proc.kill.assert_not_called()

    stuck_proc = MagicMock()
    stuck_proc.poll.return_value = None
    stuck_proc.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="x", timeout=1),
        0,
    ]
    run_mod.cancel_process(stuck_proc)
    stuck_proc.kill.assert_called_once()

    # Host CLI recipes
    recipes = run_mod.generate_cli_recipes()
    assert set(recipes) == {
        "eval_candidate",
        "homelab_harness_bench",
        "spillover_bench",
        "ssim_calibration",
        "sync_routing_snapshot",
    }
    assert "spillover_bench.py" in recipes["spillover_bench"]
