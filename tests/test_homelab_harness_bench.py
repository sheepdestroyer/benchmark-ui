"""Unit tests for homelab_harness_bench.py (100% branch coverage)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import MagicMock

import pytest

import homelab_harness_bench as bench


REFERENCE_SOLUTIONS: dict[str, dict[str, str]] = {
    "bugfix_interval_merge": {
        "interval_utils/normalize.py": (
            "def normalize_intervals(intervals):\n"
            "    result = []\n"
            "    for start, end in intervals:\n"
            "        s, e = int(start), int(end)\n"
            "        if s > e:\n"
            "            raise ValueError(f'Invalid interval: {(s, e)}')\n"
            "        result.append((s, e))\n"
            "    result.sort()\n"
            "    return result\n"
        ),
        "interval_utils/merger.py": (
            "from interval_utils.normalize import normalize_intervals\n\n"
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = normalize_intervals(intervals)\n"
            "    merged = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        prev_start, prev_end = merged[-1]\n"
            "        if start <= prev_end:\n"
            "            merged[-1] = (prev_start, max(prev_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
    },
    "retry_backoff_refactor": {
        "retry_helper.py": (
            "import asyncio\n"
            "import inspect\n"
            "import random\n\n"
            "async def retry_async(\n"
            "    fn,\n"
            "    *,\n"
            "    max_attempts=3,\n"
            "    base_delay=0.1,\n"
            "    max_delay=5.0,\n"
            "    backoff_factor=2.0,\n"
            "    jitter=0.0,\n"
            "    is_retryable=None,\n"
            "    sleep_fn=asyncio.sleep,\n"
            "    rand_fn=random.uniform,\n"
            "):\n"
            "    if max_attempts < 1 or base_delay < 0 or max_delay < 0 or backoff_factor < 1 or jitter < 0:\n"
            "        raise ValueError('Invalid retry configuration')\n"
            "    for attempt in range(1, max_attempts + 1):\n"
            "        try:\n"
            "            res = fn()\n"
            "            return await res if inspect.isawaitable(res) else res\n"
            "        except Exception as exc:\n"
            "            if attempt >= max_attempts or (is_retryable is not None and not is_retryable(exc)):\n"
            "                raise\n"
            "            delay = min(max_delay, base_delay * (backoff_factor ** (attempt - 1)))\n"
            "            if jitter > 0:\n"
            "                delay = min(max_delay, max(0.0, delay + rand_fn(0.0, jitter * delay)))\n"
            "            await sleep_fn(delay)\n"
        ),
    },
    "cli_json_summary": {
        "summarize_records.py": (
            "import argparse\n"
            "import json\n"
            "import sys\n\n"
            "def summarize_lines(lines, *, skip_malformed=False):\n"
            "    total = ok = error = other = skipped = 0\n"
            "    total_dur = 0.0\n"
            "    by_cat = {}\n"
            "    for raw in lines:\n"
            "        s = raw.strip()\n"
            "        if not s:\n"
            "            continue\n"
            "        try:\n"
            "            obj = json.loads(s)\n"
            "        except ValueError:\n"
            "            if skip_malformed:\n"
            "                skipped += 1\n"
            "                continue\n"
            "            raise\n"
            "        if not isinstance(obj, dict):\n"
            "            if skip_malformed:\n"
            "                skipped += 1\n"
            "                continue\n"
            "            raise ValueError('Record must be a JSON object')\n"
            "        total += 1\n"
            "        st = obj.get('status')\n"
            "        if st == 'ok':\n"
            "            ok += 1\n"
            "        elif st == 'error':\n"
            "            error += 1\n"
            "        else:\n"
            "            other += 1\n"
            "        cat = str(obj.get('category') or 'uncategorized')\n"
            "        by_cat[cat] = by_cat.get(cat, 0) + 1\n"
            "        total_dur += float(obj.get('duration_ms', 0.0))\n"
            "    mean_dur = round(total_dur / total, 4) if total else 0.0\n"
            "    return {\n"
            "        'total': total,\n"
            "        'ok': ok,\n"
            "        'error': error,\n"
            "        'other': other,\n"
            "        'by_category': by_cat,\n"
            "        'mean_duration_ms': mean_dur,\n"
            "        'skipped': skipped,\n"
            "    }\n\n"
            "def main(argv=None):\n"
            "    parser = argparse.ArgumentParser()\n"
            "    parser.add_argument('input_path')\n"
            "    parser.add_argument('--skip-malformed', action='store_true')\n"
            "    args = parser.parse_args(argv)\n"
            "    try:\n"
            "        if args.input_path == '-':\n"
            "            lines = sys.stdin.read().splitlines()\n"
            "        else:\n"
            "            with open(args.input_path, 'r', encoding='utf-8') as fh:\n"
            "                lines = fh.readlines()\n"
            "    except OSError as exc:\n"
            "        print(str(exc), file=sys.stderr)\n"
            "        return 2\n"
            "    try:\n"
            "        summary = summarize_lines(lines, skip_malformed=args.skip_malformed)\n"
            "    except (ValueError, TypeError) as exc:\n"
            "        print(str(exc), file=sys.stderr)\n"
            "        return 1\n"
            "    print(json.dumps(summary))\n"
            "    return 0\n\n"
            "if __name__ == '__main__':\n"
            "    sys.exit(main())\n"
        ),
    },
    "log_window_parser": {
        "log_window.py": (
            "import bisect\n"
            "from collections import deque\n"
            "import math\n\n"
            "def sliding_window_summaries(events, window_seconds=60.0):\n"
            "    if window_seconds < 0:\n"
            "        raise ValueError('window_seconds must be >= 0')\n"
            "    if not events:\n"
            "        return []\n"
            "    ordered = sorted(events, key=lambda e: e['ts'])\n"
            "    win = deque()\n"
            "    sorted_lats = []\n"
            "    err_count = 0\n"
            "    out = []\n"
            "    n_events = len(ordered)\n"
            "    idx = 0\n"
            "    while idx < n_events:\n"
            "        t = ordered[idx]['ts']\n"
            "        while idx < n_events and ordered[idx]['ts'] == t:\n"
            "            ev = ordered[idx]\n"
            "            lat = float(ev['latency_ms'])\n"
            "            is_err = int(ev.get('status', 200)) >= 500\n"
            "            win.append((t, lat, is_err))\n"
            "            bisect.insort(sorted_lats, lat)\n"
            "            if is_err:\n"
            "                err_count += 1\n"
            "            idx += 1\n"
            "        cutoff = t - window_seconds\n"
            "        while win and win[0][0] < cutoff:\n"
            "            _, old_lat, old_err = win.popleft()\n"
            "            pos = bisect.bisect_left(sorted_lats, old_lat)\n"
            "            sorted_lats.pop(pos)\n"
            "            if old_err:\n"
            "                err_count -= 1\n"
            "        n = len(sorted_lats)\n"
            "        p95 = float(sorted_lats[math.ceil(0.95 * n) - 1])\n"
            "        out.append({'ts': t, 'count': n, 'error_count': err_count, 'p95_ms': p95})\n"
            "    return out\n"
        ),
    },
}


@pytest.mark.parametrize("task_name", list(bench.TASKS))
def test_golden_tasks_starter_fails_and_reference_passes(
    tmp_path: Path, task_name: str
) -> None:
    task = bench.TASKS[task_name]
    ws = bench.materialize_workspace(task, tmp_path, work_id=task_name)

    assert ws.repo_dir.is_dir()
    assert ws.verifier_dir.is_dir()
    assert not any(ws.repo_dir.rglob("test_eval_*.py"))

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(ws.repo_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout.strip() == ""

    starter_grade = bench.grade_workspace(ws.repo_dir, ws.verifier_dir)
    assert starter_grade.passed is False
    assert starter_grade.returncode != 0

    for rel_path, content in REFERENCE_SOLUTIONS[task_name].items():
        (ws.repo_dir / rel_path).write_text(content, encoding="utf-8")

    fixed_grade = bench.grade_workspace(ws.repo_dir, ws.verifier_dir)
    assert fixed_grade.passed is True, fixed_grade.stdout + fixed_grade.stderr
    assert fixed_grade.returncode == 0


def test_grade_workspace_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=1.0, output="partial")

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    res = bench.grade_workspace(tmp_path, tmp_path, timeout=1.0)
    assert res.passed is False
    assert res.returncode == 124
    assert "timed out" in res.stderr.lower()


def test_math_helpers() -> None:
    assert bench.compute_cache_hit_ratio(0, 0) == 0.0
    assert bench.compute_cache_hit_ratio(200, 800) == 0.8
    assert bench.compute_cache_hit_ratio(1000, 900, input_includes_cache=True) == 0.9
    assert bench.compute_cache_hit_ratio(0, 0, input_includes_cache=True) == 0.0

    assert bench.estimate_pass_at_k(0, 0, 1) == 0.0
    assert bench.estimate_pass_at_k(3, 0, 1) == 0.0
    assert bench.estimate_pass_at_k(3, 2, 2) == 1.0
    assert bench.estimate_pass_at_k(4, 2, 1) == 0.5
    assert bench._mean([]) == 0.0


def test_pi_adapter_success_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    envelope = {
        "agent": "pi",
        "status": "ok",
        "model": "qwen3",
        "duration_s": 1.25,
        "text": "done",
        "error": None,
        "exit_code": 0,
        "usage": {
            "input": 100,
            "output": 50,
            "cacheRead": 300,
            "cacheWrite": 10,
            "totalTokens": 460,
            "cost": 0.0025,
            "turns": 4,
        },
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout=json.dumps(envelope), stderr=""
        ),
    )
    res = bench.run_pi_harness(tmp_path, "fix it", "qwen3", timeout=60, lock_wait=15)
    assert res.status == "ok"
    assert res.cache_hit_ratio == 0.75
    assert res.total_tokens == 460
    assert res.turns == 4
    assert res.cost_usd == 0.0025

    bad = bench.parse_pi_envelope("not json", "boom", 1, 0.5, "qwen3")
    assert bad.status == "error"
    assert bad.error == "boom"

    bad_shape = bench.parse_pi_envelope('{"unexpected": 1}', "shape", 1, 0.5, "qwen3")
    assert bad_shape.status == "error"
    assert bad_shape.error == "shape"

    bad_empty = bench.parse_pi_envelope("", "", 2, 0.5, "qwen3")
    assert bad_empty.status == "error"
    assert "Malformed pi envelope" in (bad_empty.error or "")

    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(side_effect=FileNotFoundError("agent-run")),
    )
    missing = bench.run_pi_harness(tmp_path, "fix it")
    assert missing.status == "error"
    assert missing.exit_code == 127

    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(side_effect=subprocess.TimeoutExpired(cmd="agent-run", timeout=10)),
    )
    timed_out = bench.run_pi_harness(tmp_path, "fix it", timeout=10)
    assert timed_out.status == "timeout"
    assert timed_out.exit_code == 124


def test_hermes_adapter_stream_json_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ndjson = "\n".join(
        [
            "not json",
            "{invalid json",
            "[1, 2, 3]",
            json.dumps({"type": "system", "subtype": "init"}),
            json.dumps({"type": "text", "text": "hello "}),
            json.dumps({"type": "tool_use", "name": "bash"}),
            json.dumps(
                {
                    "type": "result",
                    "exit_code": 0,
                    "text": "",
                    "duration_ms": 2500,
                    "tokens": {
                        "input": 200,
                        "output": 80,
                        "cache_read": 150,
                        "cache_write": 20,
                        "total": 280,
                        "cost": 0.01,
                    },
                }
            ),
        ]
    )
    # Verify isolated HERMES_HOME resolution & preparation
    src_hermes = tmp_path / "live_hermes"
    src_hermes.mkdir()
    (src_hermes / "config.yaml").write_text("model: local-llm\n", encoding="utf-8")
    (src_hermes / ".env").write_text("ROUTER_API_KEY=dummy\n", encoding="utf-8")
    (src_hermes / "auth.json").write_text("{}\n", encoding="utf-8")
    (src_hermes / "state.db").write_text(
        "live-db-must-stay-untouched", encoding="utf-8"
    )
    (src_hermes / "tools").mkdir()
    (src_hermes / "bin").mkdir()
    (src_hermes / "installs").mkdir()

    monkeypatch.delenv("HERMES_HOME", raising=False)
    assert bench._resolve_hermes_source_home() == Path.home() / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(src_hermes))
    assert bench._resolve_hermes_source_home() == src_hermes

    # Missing source dir and partial source dir both succeed cleanly
    empty_target = tmp_path / "iso_missing"
    empty_target.mkdir()
    bench._prepare_isolated_hermes_home(tmp_path / "does_not_exist", empty_target)
    assert list(empty_target.iterdir()) == []

    partial_src = tmp_path / "partial_hermes"
    partial_src.mkdir()
    partial_dst = tmp_path / "iso_partial"
    partial_dst.mkdir()
    bench._prepare_isolated_hermes_home(partial_src, partial_dst)
    assert list(partial_dst.iterdir()) == []

    captured_cmds: list[list[str]] = []
    captured_envs: list[dict[str, str] | None] = []
    observed_entries: list[set[str]] = []
    observed_modes: list[int] = []

    def fake_run(cmd, *a, **k):
        captured_cmds.append(list(cmd))
        env = k.get("env")
        captured_envs.append(env)
        if env and "HERMES_HOME" in env:
            iso = Path(env["HERMES_HOME"])
            observed_entries.append({p.name for p in iso.iterdir()})
            if (iso / "config.yaml").is_file():
                observed_modes.append((iso / "config.yaml").stat().st_mode & 0o777)
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=ndjson, stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = bench.run_hermes_harness(tmp_path, "fix", "m1", toolsets="file,terminal")
    assert "--toolsets" in captured_cmds[-1] and "file,terminal" in captured_cmds[-1]
    assert captured_envs[-1] is not None
    assert captured_envs[-1]["HERMES_HOME"] != str(src_hermes)
    assert captured_envs[-1]["HERMES_DISABLE_LAZY_INSTALLS"] == "1"
    assert not Path(captured_envs[-1]["HERMES_HOME"]).exists()
    assert observed_entries[-1] == {
        "config.yaml",
        ".env",
        "auth.json",
        "tools",
        "bin",
        "installs",
    }
    assert "state.db" not in observed_entries[-1]
    assert observed_modes[-1] == 0o400
    assert res.status == "ok"
    assert res.duration_s == 2.5
    assert res.text == "hello "
    assert res.turns == 1
    assert res.input_tokens == 30
    assert res.total_tokens == 280
    assert res.cache_hit_ratio == 0.75
    assert res.cost_usd == 0.01

    # Anthropic-style uncached input (total > input + output) does not double-subtract
    anth_res = bench.parse_hermes_stream_output(
        json.dumps(
            {
                "type": "result",
                "exit_code": 0,
                "text": "ok",
                "tokens": {
                    "input": 100,
                    "output": 50,
                    "cache_read": 900,
                    "total": 1050,
                },
            }
        ),
        "",
        0,
        1.0,
        "m1",
    )
    assert anth_res.input_tokens == 100
    assert anth_res.cache_hit_ratio == 0.9

    err_res = bench.parse_hermes_stream_output(
        json.dumps({"type": "result", "exit_code": 1, "error": "failed"}),
        "",
        1,
        1.0,
        "m1",
    )
    assert err_res.status == "error"
    assert err_res.error == "failed"

    plain_ok = bench.parse_hermes_stream_output("plain answer", "", 0, 1.0, "m1")
    assert plain_ok.status == "ok"
    assert plain_ok.text == "plain answer"

    plain_err = bench.parse_hermes_stream_output("", "crash", 3, 1.0, "m1")
    assert plain_err.status == "error"
    assert plain_err.error == "crash"

    monkeypatch.setattr(
        subprocess, "run", MagicMock(side_effect=FileNotFoundError("hermes"))
    )
    assert bench.run_hermes_harness(tmp_path, "fix").status == "error"

    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(side_effect=subprocess.TimeoutExpired(cmd="hermes", timeout=5)),
    )
    assert bench.run_hermes_harness(tmp_path, "fix", timeout=5).status == "timeout"


def test_opencode_adapter_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ndjson = "\n".join(
        [
            "banner",
            "{bad json",
            "[]",
            json.dumps({"type": "text", "part": {}}),
            json.dumps({"type": "text", "part": {"text": "patched"}}),
            json.dumps({"type": "step_finish", "part": {}}),
            json.dumps({"type": "other"}),
            json.dumps(
                {
                    "type": "step_finish",
                    "part": {
                        "cost": 0.005,
                        "tokens": {
                            "input": 300,
                            "output": 100,
                            "cache": {"read": 100, "write": 0},
                        },
                    },
                }
            ),
        ]
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout=ndjson, stderr=""
        ),
    )
    res = bench.run_opencode_harness(tmp_path, "fix", "m1")
    assert res.status == "ok"
    assert res.text == "patched"
    assert res.turns == 2
    assert res.cache_hit_ratio == 0.25
    assert res.cost_usd == 0.005

    err_ev = bench.parse_opencode_output(
        json.dumps({"type": "error", "error": "bad model"}), "", 0, 0.2, "m1"
    )
    assert err_ev.status == "error"
    assert err_ev.error == "bad model"

    nonzero = bench.parse_opencode_output("", "boom", 1, 0.2, "m1")
    assert nonzero.status == "error"
    assert nonzero.error == "boom"

    monkeypatch.setattr(
        subprocess, "run", MagicMock(side_effect=FileNotFoundError("opencode"))
    )
    assert bench.run_opencode_harness(tmp_path, "fix").status == "error"

    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(side_effect=subprocess.TimeoutExpired(cmd="opencode", timeout=5)),
    )
    assert bench.run_opencode_harness(tmp_path, "fix", timeout=5).status == "timeout"


def test_freehand_adapter_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        'OTHER=1\nROUTER_API_KEY="secret-from-file"\n', encoding="utf-8"
    )
    monkeypatch.delenv("FREEHAND_API_KEY", raising=False)
    monkeypatch.delenv("ROUTER_API_KEY", raising=False)
    assert bench._resolve_freehand_api_key(env_file) == "secret-from-file"

    no_key_env_file = tmp_path / ".env.empty"
    no_key_env_file.write_text("OTHER=1\n", encoding="utf-8")
    assert bench._resolve_freehand_api_key(no_key_env_file) == ""

    missing_env_file = tmp_path / "missing.env"
    monkeypatch.setenv("ROUTER_ENV_FILE", str(missing_env_file))
    assert bench._resolve_freehand_api_key() == ""

    ca_file = tmp_path / "ca.crt"
    ca_file.write_text("CERT", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "nonexistent.crt"))
    empty_built = bench._build_freehand_env(tmp_path / "home", "")
    assert "SSL_CERT_FILE" not in empty_built
    assert "FREEHAND_API_KEY" not in empty_built

    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    monkeypatch.setenv("FREEHAND_API_KEY", "k-env")
    assert bench._resolve_freehand_api_key() == "k-env"
    built = bench._build_freehand_env(tmp_path / "home", "k-env")
    assert built["FREEHAND_API_KEY"] == "k-env"
    assert built["SSL_CERT_FILE"] == str(ca_file)

    ndjson = "\n".join(
        [
            "banner",
            json.dumps({"type": "session", "id": "s1"}),
            json.dumps({"type": "text", "delta": "partial "}),
            json.dumps({"type": "model_call", "turn": 1}),
            json.dumps(
                {
                    "type": "result",
                    "status": "done",
                    "summary": "patched",
                    "model": "local-llm",
                    "usage": {
                        "model_calls": 3,
                        "input_tokens": 1000,
                        "cached_tokens": 800,
                        "cache_write_tokens": 0,
                        "output_tokens": 200,
                        "cost_usd": 0.001,
                    },
                }
            ),
        ]
    )
    captured_cmds: list[list[str]] = []
    captured_envs: list[dict[str, str] | None] = []

    def fake_run(cmd, *a, **k):
        captured_cmds.append(list(cmd))
        captured_envs.append(k.get("env"))
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=ndjson, stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("FREEHAND_BIN", "/opt/freehand")
    res = bench.run_freehand_harness(tmp_path, "fix", "local-llm")
    assert res.status == "ok"
    assert res.text == "patched"
    assert res.turns == 3
    assert res.cache_hit_ratio == 0.8
    assert res.total_tokens == 1200
    assert "--api-key-env" in captured_cmds[-1]
    idx = captured_cmds[-1].index("--api-key-env")
    assert captured_cmds[-1][idx + 1] == "FREEHAND_API_KEY"
    assert (
        captured_envs[-1] is not None
        and captured_envs[-1]["FREEHAND_API_KEY"] == "k-env"
    )

    err_res = bench.parse_freehand_output(
        "\n".join(
            [
                json.dumps({"type": "error", "message": "upstream 502"}),
                json.dumps({"type": "result", "status": "failed", "error": "aborted"}),
            ]
        ),
        "",
        1,
        0.4,
        "local-llm",
    )
    assert err_res.status == "error"
    assert "upstream 502" in (err_res.error or "")

    bad_status = bench.parse_freehand_output(
        json.dumps({"type": "result", "status": "failed"}),
        "bad stderr",
        1,
        0.4,
        "local-llm",
    )
    assert bad_status.status == "error"
    assert bad_status.error == "bad stderr"

    plain_ok = bench.parse_freehand_output(
        json.dumps({"type": "model_call", "turn": 1})
        + "\n"
        + json.dumps({"type": "text", "delta": "ok"}),
        "",
        0,
        0.2,
        "local-llm",
    )
    assert plain_ok.status == "ok"
    assert plain_ok.turns == 1

    plain_err = bench.parse_freehand_output("", "crash", 2, 0.2, "local-llm")
    assert plain_err.status == "error"
    assert plain_err.error == "crash"

    monkeypatch.setattr(
        subprocess, "run", MagicMock(side_effect=FileNotFoundError("freehand"))
    )
    assert bench.run_freehand_harness(tmp_path, "fix").status == "error"

    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(side_effect=subprocess.TimeoutExpired(cmd="freehand", timeout=5)),
    )
    assert bench.run_freehand_harness(tmp_path, "fix", timeout=5).status == "timeout"


def test_goose_adapter_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('ROUTER_API_KEY="goose-from-file"\n', encoding="utf-8")
    monkeypatch.delenv("GOOSE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ROUTER_API_KEY", raising=False)
    monkeypatch.delenv("FREEHAND_API_KEY", raising=False)
    assert bench._resolve_goose_api_key(env_file) == "goose-from-file"

    monkeypatch.setenv("GOOSE_API_KEY", "g-key")
    assert bench._resolve_goose_api_key() == "g-key"

    ca_file = tmp_path / "ca.crt"
    ca_file.write_text("CERT", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing.crt"))
    bare_env = bench._build_goose_env(
        tmp_path / "h1",
        "",
        model="local-llm",
        api_host="https://llm-routing.vendeuvre.lan/",
    )
    assert "SSL_CERT_FILE" not in bare_env
    assert "OPENAI_API_KEY" not in bare_env
    assert bare_env["OPENAI_HOST"] == "https://llm-routing.vendeuvre.lan"

    monkeypatch.setenv("SSL_CERT_FILE", str(ca_file))
    full_env = bench._build_goose_env(
        tmp_path / "h2",
        "g-key",
        model="local-llm",
        api_host="https://llm-routing.vendeuvre.lan",
    )
    assert full_env["SSL_CERT_FILE"] == str(ca_file)
    assert full_env["OPENAI_API_KEY"] == "g-key"

    ndjson = "\n".join(
        [
            "banner",
            json.dumps({"type": "message", "message": "not-a-dict"}),
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "id": "m1",
                        "content": [
                            "ignore-str",
                            {"type": "text", "text": "fixed "},
                            {"type": "toolRequest", "name": "shell"},
                        ],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "user",
                        "content": [{"type": "text", "text": ""}],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": 123,
                        "content": "not-a-list",
                    },
                }
            ),
            json.dumps({"type": "other"}),
            json.dumps(
                {
                    "type": "complete",
                    "input_tokens": 1000,
                    "output_tokens": 200,
                    "cache_read_input_tokens": 800,
                    "cache_write_input_tokens": 0,
                    "total_tokens": 1200,
                    "cost_usd": 0.002,
                }
            ),
        ]
    )
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, *a, **k):
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=ndjson, stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("GOOSE_BIN", "/opt/goose")
    res = bench.run_goose_harness(tmp_path, "fix it", "local-llm", max_turns=12)
    assert res.status == "ok"
    assert res.harness == "goose"
    assert res.turns == 1
    assert res.text == "fixed "
    assert res.cache_hit_ratio == 0.8
    assert res.total_tokens == 1200
    assert res.cost_usd == 0.002
    assert captured_cmds[-1][:2] == ["/opt/goose", "run"]
    assert "--max-turns" in captured_cmds[-1]

    # Turn transition fallback without message IDs + error item + error event
    err_ndjson = "\n".join(
        [
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "error", "message": "tool failed"}],
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message",
                    "message": {
                        "role": "assistant",
                        "content": [],
                    },
                }
            ),
            json.dumps({"type": "error", "error": "fatal"}),
        ]
    )
    err_res = bench.parse_goose_output(err_ndjson, "", 1, 0.5, "local-llm")
    assert err_res.status == "error"
    assert err_res.turns == 1
    assert "tool failed" in (err_res.error or "")
    assert "fatal" in (err_res.error or "")

    # Plain non-zero fallback without JSON errors + input < cache_r branch
    plain_err = bench.parse_goose_output(
        json.dumps(
            {
                "type": "complete",
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 500,
            }
        ),
        "goose crash",
        2,
        0.3,
        "local-llm",
    )
    assert plain_err.status == "error"
    assert plain_err.error == "goose crash"
    assert plain_err.input_tokens == 100

    monkeypatch.setattr(
        subprocess, "run", MagicMock(side_effect=FileNotFoundError("goose"))
    )
    assert bench.run_goose_harness(tmp_path, "fix").status == "error"

    monkeypatch.setattr(
        subprocess,
        "run",
        MagicMock(side_effect=subprocess.TimeoutExpired(cmd="goose", timeout=5)),
    )
    assert bench.run_goose_harness(tmp_path, "fix", timeout=5).status == "timeout"


def test_run_benchmark_suite_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    call_counter = {"n": 0}

    def fake_runner(
        workdir: Path, prompt: str, model: str, **kwargs
    ) -> bench.HarnessResult:
        call_counter["n"] += 1
        # Pass on repeat 2 only for bugfix_interval_merge
        if call_counter["n"] % 2 == 0 and (workdir / "interval_utils").is_dir():
            for rel, content in REFERENCE_SOLUTIONS["bugfix_interval_merge"].items():
                (workdir / rel).write_text(content, encoding="utf-8")
        return bench.HarnessResult(
            harness="pi",
            model=model,
            status="ok",
            duration_s=1.5,
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=100,
            total_tokens=250,
            cache_hit_ratio=0.5,
            cost_usd=0.01,
            turns=2,
        )

    monkeypatch.setitem(
        bench.HARNESS_ADAPTERS,
        "pi",
        bench.HarnessSpec(name="pi", runner=fake_runner),
    )

    out_dir = tmp_path / "out"
    rc = bench.main(
        [
            "--tasks",
            "bugfix_interval_merge",
            "--harnesses",
            "pi",
            "--repeats",
            "2",
            "--output-dir",
            str(out_dir),
            "--keep-workspaces",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "# Homelab Agentic Coding Benchmark Report" in stdout
    assert (out_dir / "results.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "workspaces").is_dir()

    data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    summary = data["summary"]["by_harness"]["pi"]
    assert summary["passed"] == 1
    assert summary["runs"] == 2
    assert summary["pass_at_1"] == 0.5
    assert summary["pass_at_2"] == 1.0

    # Test hermes and opencode dispatch + ephemeral cleanup + langfuse opt-in
    monkeypatch.setitem(
        bench.HARNESS_ADAPTERS,
        "hermes",
        bench.HarnessSpec(name="hermes", runner=fake_runner),
    )
    monkeypatch.setitem(
        bench.HARNESS_ADAPTERS,
        "opencode",
        bench.HarnessSpec(name="opencode", runner=fake_runner),
    )
    monkeypatch.setitem(
        bench.HARNESS_ADAPTERS,
        "freehand",
        bench.HarnessSpec(name="freehand", runner=fake_runner),
    )
    monkeypatch.setitem(
        bench.HARNESS_ADAPTERS,
        "goose",
        bench.HarnessSpec(name="goose", runner=fake_runner),
    )
    monkeypatch.setattr(
        bench,
        "grade_workspace",
        lambda *a, **k: bench.GradeResult(passed=True, returncode=0, duration_s=0.01),
    )
    out_dir_2 = tmp_path / "out2"
    payload = bench.run_benchmark_suite(
        tasks=None,
        harnesses=None,
        repeats=1,
        output_dir=out_dir_2,
        keep_workspaces=False,
        enable_langfuse=True,
    )
    assert payload["schema_version"] == "harness-bench-v2"
    assert "langfuse" in payload
    assert not (out_dir_2 / "workspaces").exists()


def test_cli_list_and_validation_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.main(["--list-tasks"]) == 0
    listed = capsys.readouterr().out
    for name in bench.TASKS:
        assert name in listed

    assert bench.main(["--tasks", "does_not_exist"]) == 2
    assert "Unknown task" in capsys.readouterr().err

    assert bench.main(["--harnesses", "unknown_agent"]) == 2
    assert "Unknown harness" in capsys.readouterr().err

    assert bench.main(["--tasks", " , "]) == 2
    assert "At least one task" in capsys.readouterr().err

    with pytest.raises(ValueError, match="repeats must be >= 1"):
        bench.run_benchmark_suite(repeats=0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="Unknown task"):
        bench.run_benchmark_suite(tasks=["bad"], output_dir=tmp_path)
    with pytest.raises(ValueError, match="Unknown harness"):
        bench.run_benchmark_suite(harnesses=["bad"], output_dir=tmp_path)


def test_record_langfuse_results(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_payload = {
        "metadata": {"model": "local-llm"},
        "summary": {"by_harness": {"pi": {"pass_at_1": 1.0, "mean_duration_s": 2.0}}},
    }

    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    res_no_env = bench.record_langfuse_results(sample_payload)
    assert res_no_env["recorded"] is False

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setitem(sys.modules, "langfuse", None)
    res_no_pkg = bench.record_langfuse_results(sample_payload)
    assert res_no_pkg == {"recorded": False, "reason": "langfuse package not installed"}

    # SDK v5: root span via start_as_current_observation + span.score_trace
    fake_span = MagicMock()
    cm = MagicMock()
    cm.__enter__.return_value = fake_span
    cm.__exit__.return_value = False
    fake_client = MagicMock()
    fake_client.start_as_current_observation.return_value = cm
    fake_mod = types.SimpleNamespace(Langfuse=lambda: fake_client)
    monkeypatch.setitem(sys.modules, "langfuse", fake_mod)
    res_ok = bench.record_langfuse_results(sample_payload)
    assert res_ok == {"recorded": True, "harnesses": ["pi"]}
    fake_client.start_as_current_observation.assert_called_once_with(
        as_type="span",
        name="homelab-harness-bench:pi",
        metadata={"model": "local-llm"},
        output={"pass_at_1": 1.0, "mean_duration_s": 2.0},
    )
    assert fake_span.score_trace.call_args_list[0].kwargs == {
        "name": "pass_at_1",
        "value": 1.0,
    }
    assert fake_span.score_trace.call_args_list[1].kwargs == {
        "name": "mean_duration_s",
        "value": 2.0,
    }
    fake_client.flush.assert_called_once()

    def raising_client():
        raise RuntimeError("network down")

    monkeypatch.setitem(
        sys.modules, "langfuse", types.SimpleNamespace(Langfuse=raising_client)
    )
    res_err = bench.record_langfuse_results(sample_payload)
    assert res_err == {"recorded": False, "reason": "network down"}
