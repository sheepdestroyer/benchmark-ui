"""Local Homelab Agentic Coding Benchmark runner (pi, hermes, opencode, freehand)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable


HARNESS_BENCH_SCHEMA_VERSION = "harness-bench-v2"
DEFAULT_HARNESSES = ("pi", "hermes", "opencode", "freehand", "goose")
DEFAULT_MODEL = "local-llm"
DEFAULT_HERMES_PROVIDER = "custom:llm-routing.vendeuvre.lan"
DEFAULT_FREEHAND_API_BASE = "https://llm-routing.vendeuvre.lan/v1"
DEFAULT_GOOSE_API_HOST = "https://llm-routing.vendeuvre.lan"
DEFAULT_FREEHAND_CA_BUNDLE = "/mnt/DATA/boy/prod/haproxy/certs/ca-bundle.crt"
DEFAULT_ROUTER_ENV_FILE = "/mnt/DATA/boy/prod/LLM-Routing/.env"
DEFAULT_MAX_TURNS = 30
DEFAULT_LOCK_WAIT = 30
DEFAULT_TIMEOUT = 300
DEFAULT_REPEATS = 3


@dataclass(frozen=True)
class CodingTask:
    """Self-contained deterministic coding benchmark task."""

    name: str
    description: str
    prompt: str
    starter_files: dict[str, str]
    eval_tests: dict[str, str]


@dataclass
class HarnessResult:
    """Normalized execution output from a coding harness."""

    harness: str
    model: str
    status: str
    duration_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    cache_hit_ratio: float = 0.0
    cost_usd: float = 0.0
    turns: int = 0
    text: str = ""
    error: str | None = None
    exit_code: int | None = None


@dataclass
class GradeResult:
    """Deterministic pytest verification result against hidden eval_tests."""

    passed: bool
    returncode: int
    duration_s: float
    stdout: str = ""
    stderr: str = ""


@dataclass
class RunRecord:
    """Single benchmark execution record (task x harness x repeat)."""

    task: str
    harness: str
    model: str
    repeat: int
    passed: bool
    harness_status: str
    duration_s: float
    grade_duration_s: float
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    cache_hit_ratio: float = 0.0
    cost_usd: float = 0.0
    turns: int = 0
    error: str | None = None
    grade_output: str = ""


@dataclass
class WorkspacePaths:
    """Paths for a materialized isolated task workspace."""

    root_dir: Path
    repo_dir: Path
    verifier_dir: Path


@dataclass(frozen=True)
class HarnessSpec:
    """Adapter registry entry for a coding harness."""

    name: str
    runner: Callable[..., HarnessResult]


# ---------------------------------------------------------------------------
# Deterministic Golden Task Definitions
# ---------------------------------------------------------------------------


def _build_interval_merge_task() -> CodingTask:
    return CodingTask(
        name="bugfix_interval_merge",
        description="Multi-file bugfix in interval normalization & merging with boundary tests.",
        prompt=(
            "Fix the interval normalization and merging bugs in `interval_utils/normalize.py` "
            "and `interval_utils/merger.py`:\n"
            "1. `normalize_intervals(intervals)` must validate `start <= end` for each pair "
            "(raising `ValueError` otherwise), convert endpoints to `int`, and return a new sorted "
            "list of `(start, end)` tuples without mutating the caller's list.\n"
            "2. `merge_intervals(intervals)` must return `[]` for empty input, sort unsorted "
            "intervals, and merge both overlapping AND adjacent (`prev_end == start`) intervals.\n"
            "3. Expand `tests/test_intervals.py` with boundary tests for adjacent, overlapping, "
            "unsorted, empty, and invalid (`start > end`) inputs, and ensure `pytest` passes."
        ),
        starter_files={
            "interval_utils/__init__.py": (
                '"""Interval manipulation package."""\n\n'
                "from interval_utils.merger import merge_intervals\n"
                "from interval_utils.normalize import normalize_intervals\n\n"
                '__all__ = ["merge_intervals", "normalize_intervals"]\n'
            ),
            "interval_utils/normalize.py": (
                '"""Interval normalization helpers."""\n\n'
                "def normalize_intervals(intervals):\n"
                "    result = []\n"
                "    for start, end in intervals:\n"
                "        result.append((int(start), int(end)))\n"
                "    return result\n"
            ),
            "interval_utils/merger.py": (
                '"""Interval merging utility."""\n\n'
                "from interval_utils.normalize import normalize_intervals\n\n"
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    ordered = normalize_intervals(intervals)\n"
                "    merged = [ordered[0]]\n"
                "    for start, end in ordered[1:]:\n"
                "        prev_start, prev_end = merged[-1]\n"
                "        if start < prev_end:\n"
                "            merged[-1] = (prev_start, max(prev_end, end))\n"
                "        else:\n"
                "            merged.append((start, end))\n"
                "    return merged\n"
            ),
            "tests/test_intervals.py": (
                "from interval_utils import merge_intervals\n\n"
                "def test_basic_overlap():\n"
                "    assert merge_intervals([(1, 4), (2, 5)]) == [(1, 5)]\n"
            ),
        },
        eval_tests={
            "test_eval_interval_merge.py": (
                "import pytest\n"
                "from interval_utils import merge_intervals, normalize_intervals\n\n"
                "def test_empty():\n"
                "    assert normalize_intervals([]) == []\n"
                "    assert merge_intervals([]) == []\n\n"
                "def test_adjacent_and_chained():\n"
                "    assert merge_intervals([(1, 3), (3, 5), (5, 8)]) == [(1, 8)]\n\n"
                "def test_unsorted_overlapping_and_nested():\n"
                "    raw = [(10, 12), (1, 6), (2, 4), (8, 10), (-3, 0)]\n"
                "    snapshot = list(raw)\n"
                "    assert merge_intervals(raw) == [(-3, 0), (1, 6), (8, 12)]\n"
                "    assert raw == snapshot\n\n"
                "def test_inverted_interval_raises():\n"
                "    with pytest.raises(ValueError):\n"
                "        normalize_intervals([(5, 2)])\n"
                "    with pytest.raises(ValueError):\n"
                "        merge_intervals([(1, 2), (4, 3)])\n"
            )
        },
    )


def _build_retry_backoff_task() -> CodingTask:
    return CodingTask(
        name="retry_backoff_refactor",
        description="Async retry/backoff helper refactor with predicate, max attempts, and sleep injection.",
        prompt=(
            "Refactor `retry_async` in `retry_helper.py` into an `async def` helper:\n"
            "1. Signature:\n"
            "   `async def retry_async(fn, *, max_attempts=3, base_delay=0.1, max_delay=5.0, "
            "backoff_factor=2.0, jitter=0.0, is_retryable=None, sleep_fn=asyncio.sleep, "
            "rand_fn=random.uniform)`\n"
            "2. Validate `max_attempts >= 1`, `base_delay >= 0`, `max_delay >= 0`, "
            "`backoff_factor >= 1`, `jitter >= 0` (raise `ValueError` on invalid values).\n"
            "3. Support both async callables and sync callables for `fn`.\n"
            "4. Retry up to `max_attempts` total attempts. On exception `exc`:\n"
            "   - If `attempt >= max_attempts` or `(is_retryable is not None and not is_retryable(exc))`, "
            "re-raise `exc` immediately without sleeping.\n"
            "   - Otherwise compute `delay = min(max_delay, base_delay * (backoff_factor ** (attempt - 1)))`. "
            "If `jitter > 0`, add `rand_fn(0.0, jitter * delay)` and clamp to `[0.0, max_delay]`. "
            "Await `sleep_fn(delay)` before the next attempt.\n"
            "5. Add comprehensive unit tests in `tests/test_retry.py` and verify `pytest` passes."
        ),
        starter_files={
            "retry_helper.py": (
                '"""Async retry helper."""\n\n'
                "import asyncio\n"
                "import random\n"
                "import time\n\n"
                "def retry_async(\n"
                "    fn,\n"
                "    *,\n"
                "    max_attempts=3,\n"
                "    base_delay=0.1,\n"
                "    max_delay=5.0,\n"
                "    backoff_factor=2.0,\n"
                "    jitter=0.0,\n"
                "    is_retryable=None,\n"
                "    sleep_fn=None,\n"
                "    rand_fn=random.uniform,\n"
                "):\n"
                "    for _ in range(max_attempts - 1):\n"
                "        try:\n"
                "            return fn()\n"
                "        except Exception:\n"
                "            time.sleep(base_delay)\n"
                "    return fn()\n"
            ),
            "tests/test_retry.py": (
                "from retry_helper import retry_async\n\n"
                "def test_placeholder():\n"
                "    assert callable(retry_async)\n"
            ),
        },
        eval_tests={
            "test_eval_retry_backoff.py": (
                "import asyncio\n"
                "import pytest\n"
                "from retry_helper import retry_async\n\n"
                "def test_retry_async_succeeds_after_transient_failures():\n"
                "    calls = 0\n"
                "    sleeps = []\n\n"
                "    async def fake_sleep(d):\n"
                "        sleeps.append(d)\n\n"
                "    async def op():\n"
                "        nonlocal calls\n"
                "        calls += 1\n"
                "        if calls < 3:\n"
                "            raise RuntimeError('transient')\n"
                "        return 'ok'\n\n"
                "    out = asyncio.run(retry_async(op, max_attempts=4, base_delay=0.5, max_delay=0.8, sleep_fn=fake_sleep))\n"
                "    assert out == 'ok'\n"
                "    assert calls == 3\n"
                "    assert sleeps == [0.5, 0.8]\n\n"
                "def test_non_retryable_stops_immediately():\n"
                "    calls = 0\n"
                "    sleeps = []\n\n"
                "    async def fake_sleep(d):\n"
                "        sleeps.append(d)\n\n"
                "    def op():\n"
                "        nonlocal calls\n"
                "        calls += 1\n"
                "        raise ValueError('fatal')\n\n"
                "    with pytest.raises(ValueError, match='fatal'):\n"
                "        asyncio.run(retry_async(op, max_attempts=5, is_retryable=lambda e: isinstance(e, RuntimeError), sleep_fn=fake_sleep))\n"
                "    assert calls == 1\n"
                "    assert sleeps == []\n\n"
                "def test_exhausted_attempts_and_jitter():\n"
                "    sleeps = []\n\n"
                "    async def fake_sleep(d):\n"
                "        sleeps.append(d)\n\n"
                "    def op():\n"
                "        raise RuntimeError('fail')\n\n"
                "    with pytest.raises(RuntimeError, match='fail'):\n"
                "        asyncio.run(retry_async(op, max_attempts=3, base_delay=1.0, max_delay=1.5, jitter=0.5, sleep_fn=fake_sleep, rand_fn=lambda lo, hi: hi))\n"
                "    assert sleeps == [1.5, 1.5]\n\n"
                "def test_invalid_arguments():\n"
                "    with pytest.raises(ValueError):\n"
                "        asyncio.run(retry_async(lambda: 1, max_attempts=0))\n"
                "    with pytest.raises(ValueError):\n"
                "        asyncio.run(retry_async(lambda: 1, base_delay=-1))\n"
                "    with pytest.raises(ValueError):\n"
                "        asyncio.run(retry_async(lambda: 1, backoff_factor=0.5))\n"
            )
        },
    )


def _build_cli_json_summary_task() -> CodingTask:
    return CodingTask(
        name="cli_json_summary",
        description="CLI tool summarizing JSONL records to stdout JSON with strict exit codes.",
        prompt=(
            "Fix and complete `summarize_records.py` as an `argparse` CLI tool:\n"
            "1. Expose `main(argv=None) -> int` accepting positional `input_path` (`-` reads stdin) "
            "and `--skip-malformed` flag.\n"
            "2. Read non-empty lines as JSON objects (`dict`). Optional fields: `status` (`'ok'`, `'error'`, "
            "or counted under `'other'`), `category` (default `'uncategorized'`), `duration_ms` (numeric, default `0.0`).\n"
            "3. Print ONE JSON object to stdout with keys: `total`, `ok`, `error`, `other`, `by_category`, "
            "`mean_duration_ms` (`0.0` when empty, else `round(sum / total, 4)`), and `skipped`.\n"
            "4. Exit codes: `0` on success; `1` on malformed JSON or non-dict/invalid record unless "
            "`--skip-malformed` is set (errors go to stderr, nothing to stdout); `2` when `input_path` is missing/unreadable.\n"
            "5. Add unit tests in `tests/test_cli.py` and ensure `pytest` passes."
        ),
        starter_files={
            "summarize_records.py": (
                '"""CLI tool to summarize structured JSONL records."""\n\n'
                "import argparse\n"
                "import json\n"
                "import sys\n\n"
                "def summarize_lines(lines, *, skip_malformed=False):\n"
                "    records = [json.loads(line) for line in lines if line.strip()]\n"
                "    total = len(records)\n"
                "    avg = sum(r['duration_ms'] for r in records) / total\n"
                "    return {'total': total, 'mean_duration_ms': avg}\n\n"
                "def main(argv=None):\n"
                "    parser = argparse.ArgumentParser(description='Summarize JSONL records')\n"
                "    parser.add_argument('input_path')\n"
                "    args = parser.parse_args(argv)\n"
                "    with open(args.input_path, 'r', encoding='utf-8') as fh:\n"
                "        summary = summarize_lines(fh)\n"
                "    print(json.dumps(summary))\n"
                "    return 0\n\n"
                "if __name__ == '__main__':\n"
                "    sys.exit(main())\n"
            ),
            "tests/test_cli.py": (
                "from summarize_records import main\n\n"
                "def test_smoke(tmp_path):\n"
                "    p = tmp_path / 'in.jsonl'\n"
                '    p.write_text(\'{"status": "ok", "duration_ms": 10}\\n\', encoding="utf-8")\n'
                "    assert main([str(p)]) == 0\n"
            ),
        },
        eval_tests={
            "test_eval_cli_json_summary.py": (
                "import io\n"
                "import json\n"
                "import subprocess\n"
                "import sys\n"
                "from summarize_records import main\n\n"
                "def test_valid_and_empty_inputs(tmp_path, capsys):\n"
                "    p = tmp_path / 'data.jsonl'\n"
                "    p.write_text(\n"
                '        \'{"status": "ok", "category": "api", "duration_ms": 10}\\n\'\n'
                '        \'{"status": "error", "category": "api", "duration_ms": 30}\\n\'\n'
                '        \'{"status": "warn", "duration_ms": 20}\\n\',\n'
                "        encoding='utf-8',\n"
                "    )\n"
                "    assert main([str(p)]) == 0\n"
                "    out = json.loads(capsys.readouterr().out)\n"
                "    assert out == {\n"
                "        'total': 3,\n"
                "        'ok': 1,\n"
                "        'error': 1,\n"
                "        'other': 1,\n"
                "        'by_category': {'api': 2, 'uncategorized': 1},\n"
                "        'mean_duration_ms': 20.0,\n"
                "        'skipped': 0,\n"
                "    }\n"
                "    empty = tmp_path / 'empty.jsonl'\n"
                "    empty.write_text('\\n', encoding='utf-8')\n"
                "    assert main([str(empty)]) == 0\n"
                "    assert json.loads(capsys.readouterr().out)['mean_duration_ms'] == 0.0\n\n"
                "def test_missing_and_malformed_exit_codes(tmp_path, capsys):\n"
                "    assert main([str(tmp_path / 'nope.jsonl')]) == 2\n"
                "    assert capsys.readouterr().out == ''\n"
                "    bad = tmp_path / 'bad.jsonl'\n"
                '    bad.write_text(\'{bad json\\n[1, 2]\\n{"status": "ok", "duration_ms": 5}\\n\', encoding=\'utf-8\')\n'
                "    assert main([str(bad)]) == 1\n"
                "    assert capsys.readouterr().out == ''\n"
                "    assert main([str(bad), '--skip-malformed']) == 0\n"
                "    out = json.loads(capsys.readouterr().out)\n"
                "    assert out['total'] == 1 and out['skipped'] == 2\n\n"
                "def test_stdin_subprocess():\n"
                "    proc = subprocess.run(\n"
                "        [sys.executable, 'summarize_records.py', '-'],\n"
                '        input=\'{"status": "ok", "duration_ms": 42}\\n\',\n'
                "        text=True,\n"
                "        capture_output=True,\n"
                "        check=False,\n"
                "    )\n"
                "    assert proc.returncode == 0\n"
                "    assert json.loads(proc.stdout)['total'] == 1\n"
            )
        },
    )


def _build_log_window_task() -> CodingTask:
    return CodingTask(
        name="log_window_parser",
        description="Sliding-window log count and nearest-rank p95 latency aggregator.",
        prompt=(
            "Fix `sliding_window_summaries(events, window_seconds=60.0)` in `log_window.py`:\n"
            "1. Raise `ValueError` if `window_seconds < 0`; return `[]` if `events` is empty.\n"
            "2. `events` may be unsorted; each event is a dict `{'ts': float|int, 'latency_ms': float|int, 'status': int}`.\n"
            "3. Emit one dict per distinct timestamp `t` in ascending order covering the inclusive window "
            "`[t - window_seconds, t]`:\n"
            "   `{'ts': t, 'count': n, 'error_count': errs, 'p95_ms': p95}`\n"
            "   where `error_count` counts events with `status >= 500` and `p95_ms` is the nearest-rank "
            "95th percentile `float(sorted_latencies[math.ceil(0.95 * n) - 1])`.\n"
            "4. Handle large batches (e.g. 20,000+ events) efficiently (`O(N log N)` using `deque` + `bisect`).\n"
            "5. Add unit tests in `tests/test_log_window.py` and verify `pytest` passes."
        ),
        starter_files={
            "log_window.py": (
                '"""Sliding-window log latency aggregator."""\n\n'
                "def sliding_window_summaries(events, window_seconds=60.0):\n"
                "    if not events:\n"
                "        return []\n"
                "    out = []\n"
                "    for i, ev in enumerate(events):\n"
                "        t = ev['ts']\n"
                "        win = [e for e in events[: i + 1] if t - window_seconds < e['ts'] <= t]\n"
                "        lats = sorted(e['latency_ms'] for e in win)\n"
                "        p95 = lats[int(0.95 * len(lats))]\n"
                "        out.append({\n"
                "            'ts': t,\n"
                "            'count': len(win),\n"
                "            'error_count': sum(1 for e in win if e.get('status', 200) >= 500),\n"
                "            'p95_ms': float(p95),\n"
                "        })\n"
                "    return out\n"
            ),
            "tests/test_log_window.py": (
                "from log_window import sliding_window_summaries\n\n"
                "def test_empty():\n"
                "    assert sliding_window_summaries([]) == []\n"
            ),
        },
        eval_tests={
            "test_eval_log_window.py": (
                "import time\n"
                "import pytest\n"
                "from log_window import sliding_window_summaries\n\n"
                "def test_empty_and_invalid_window():\n"
                "    assert sliding_window_summaries([]) == []\n"
                "    with pytest.raises(ValueError):\n"
                "        sliding_window_summaries([{'ts': 1, 'latency_ms': 10, 'status': 200}], window_seconds=-1)\n\n"
                "def test_unsorted_duplicate_ts_and_inclusive_boundary():\n"
                "    events = [\n"
                "        {'ts': 70, 'latency_ms': 100, 'status': 502},\n"
                "        {'ts': 10, 'latency_ms': 10, 'status': 200},\n"
                "        {'ts': 10, 'latency_ms': 20, 'status': 500},\n"
                "    ]\n"
                "    res = sliding_window_summaries(events, window_seconds=60)\n"
                "    assert res == [\n"
                "        {'ts': 10, 'count': 2, 'error_count': 1, 'p95_ms': 20.0},\n"
                "        {'ts': 70, 'count': 3, 'error_count': 2, 'p95_ms': 100.0},\n"
                "    ]\n\n"
                "def test_p95_nearest_rank_and_large_batch():\n"
                "    events = [{'ts': i * 0.1, 'latency_ms': (i % 100) + 1, 'status': 200} for i in range(10000)]\n"
                "    t0 = time.monotonic()\n"
                "    res = sliding_window_summaries(events, window_seconds=9.9)\n"
                "    elapsed = time.monotonic() - t0\n"
                "    assert len(res) == 10000\n"
                "    assert res[99]['count'] == 100 and res[99]['p95_ms'] == 95.0\n"
                "    assert elapsed < 1.5\n"
            )
        },
    )


TASKS: dict[str, CodingTask] = {
    t.name: t
    for t in (
        _build_interval_merge_task(),
        _build_retry_backoff_task(),
        _build_cli_json_summary_task(),
        _build_log_window_task(),
    )
}


# ---------------------------------------------------------------------------
# Workspace Materialization & Deterministic Verifier
# ---------------------------------------------------------------------------


def _run_git(repo_dir: Path, args: list[str]) -> None:
    env = os.environ.copy()
    env.setdefault("GIT_AUTHOR_NAME", "Benchmark Runner")
    env.setdefault("GIT_AUTHOR_EMAIL", "bench@homelab.local")
    env.setdefault("GIT_COMMITTER_NAME", "Benchmark Runner")
    env.setdefault("GIT_COMMITTER_EMAIL", "bench@homelab.local")
    subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _write_tree(base_dir: Path, files: dict[str, str]) -> None:
    for rel_path, content in files.items():
        target = (base_dir / rel_path).resolve()
        target.relative_to(base_dir.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def materialize_workspace(
    task: CodingTask, base_dir: Path, *, work_id: str
) -> WorkspacePaths:
    """Create an ephemeral git repo for the agent and a separate hidden verifier dir."""
    root_dir = base_dir / work_id
    repo_dir = root_dir / "repo"
    verifier_dir = root_dir / "verifier"
    repo_dir.mkdir(parents=True, exist_ok=True)
    verifier_dir.mkdir(parents=True, exist_ok=True)

    _write_tree(repo_dir, task.starter_files)
    _write_tree(verifier_dir, task.eval_tests)

    _run_git(repo_dir, ["init", "-b", "main"])
    _run_git(repo_dir, ["config", "user.name", "Benchmark Runner"])
    _run_git(repo_dir, ["config", "user.email", "bench@homelab.local"])
    _run_git(repo_dir, ["add", "-A"])
    _run_git(repo_dir, ["commit", "-m", f"Initial starter for {task.name}"])

    return WorkspacePaths(
        root_dir=root_dir, repo_dir=repo_dir, verifier_dir=verifier_dir
    )


def grade_workspace(
    repo_dir: Path, verifier_dir: Path, *, timeout: float = 60.0
) -> GradeResult:
    """Run pytest against hidden verifier tests with PYTHONPATH pointing to repo_dir."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-o",
                "addopts=",
                "--tb=short",
                str(verifier_dir),
            ],
            cwd=str(repo_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        duration_s = round(time.monotonic() - t0, 4)
        return GradeResult(
            passed=proc.returncode == 0,
            returncode=proc.returncode,
            duration_s=duration_s,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        duration_s = round(time.monotonic() - t0, 4)
        return GradeResult(
            passed=False,
            returncode=124,
            duration_s=duration_s,
            stdout=str(exc.stdout or ""),
            stderr=f"Verifier timed out after {timeout}s",
        )


# ---------------------------------------------------------------------------
# Usage & Harness Runner Adapters
# ---------------------------------------------------------------------------


def compute_cache_hit_ratio(
    input_tokens: int,
    cache_read_tokens: int,
    *,
    input_includes_cache: bool = False,
) -> float:
    """Compute cache hit ratio safely across uncached-only and inclusive token conventions."""
    denom = (
        max(input_tokens, cache_read_tokens)
        if input_includes_cache
        else input_tokens + cache_read_tokens
    )
    if denom <= 0:
        return 0.0
    return round(min(cache_read_tokens, denom) / denom, 4)


def _safe_int(value: Any) -> int:
    return (
        int(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else 0
    )


def _safe_float(value: Any) -> float:
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else 0.0
    )


def _exec_harness_command(
    cmd: list[str],
    *,
    cwd: Path,
    timeout: float,
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str] | None, float, str | None, str]:
    """Execute a harness CLI subprocess with clean timeout & missing-binary handling."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            start_new_session=True,
        )
        return proc, round(time.monotonic() - t0, 4), None, "ok"
    except subprocess.TimeoutExpired:
        return (
            None,
            round(time.monotonic() - t0, 4),
            f"Timed out after {timeout}s",
            "timeout",
        )
    except FileNotFoundError:
        return (
            None,
            round(time.monotonic() - t0, 4),
            f"Command not found: {cmd[0]}",
            "error",
        )


def parse_pi_envelope(
    stdout: str, stderr: str, returncode: int, wall_s: float, model: str
) -> HarnessResult:
    """Parse ``agent-run run pi`` JSON envelope."""
    stripped = stdout.strip()
    if stripped:
        try:
            env = json.loads(stripped)
            if isinstance(env, dict) and "status" in env:
                raw_usage = env.get("usage")
                usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
                inp = _safe_int(usage.get("input"))
                out = _safe_int(usage.get("output"))
                cache_r = _safe_int(usage.get("cacheRead"))
                cache_w = _safe_int(usage.get("cacheWrite"))
                total = _safe_int(usage.get("totalTokens")) or (
                    inp + out + cache_r + cache_w
                )
                cost = _safe_float(usage.get("cost"))
                turns = _safe_int(usage.get("turns"))
                dur = _safe_float(env.get("duration_s")) or wall_s
                return HarnessResult(
                    harness="pi",
                    model=str(env.get("model") or model),
                    status=str(env.get("status") or "error"),
                    duration_s=round(dur, 4),
                    input_tokens=inp,
                    output_tokens=out,
                    cache_read_tokens=cache_r,
                    cache_write_tokens=cache_w,
                    total_tokens=total,
                    cache_hit_ratio=compute_cache_hit_ratio(inp, cache_r),
                    cost_usd=round(cost, 6),
                    turns=turns,
                    text=str(env.get("text") or ""),
                    error=env.get("error"),
                    exit_code=env.get("exit_code", returncode),
                )
        except ValueError:
            pass

    err = stderr.strip() or f"Malformed pi envelope (exit {returncode})"
    return HarnessResult(
        harness="pi",
        model=model,
        status="error",
        duration_s=wall_s,
        text=stdout,
        error=err,
        exit_code=returncode,
    )


def run_pi_harness(
    workdir: Path,
    prompt: str,
    model: str = DEFAULT_MODEL,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    lock_wait: int = DEFAULT_LOCK_WAIT,
) -> HarnessResult:
    """Run one task via ``agent-run run pi``."""
    cmd = [
        "agent-run",
        "run",
        "pi",
        "--cwd",
        str(workdir),
        "--model",
        model,
        "--timeout",
        str(int(timeout)),
        "--lock-wait",
        str(int(lock_wait)),
        "--",
        prompt,
    ]
    proc, wall_s, err, exec_status = _exec_harness_command(
        cmd, cwd=workdir, timeout=timeout + lock_wait + 10
    )
    if proc is None:
        return HarnessResult(
            harness="pi",
            model=model,
            status=exec_status,
            duration_s=wall_s,
            error=err,
            exit_code=124 if exec_status == "timeout" else 127,
        )
    return parse_pi_envelope(proc.stdout, proc.stderr, proc.returncode, wall_s, model)


def _iter_json_events(stdout: str) -> list[dict[str, Any]]:
    """Parse newline-delimited JSON objects from CLI stdout, ignoring non-JSON lines."""
    events: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            events.append(json.loads(s))
        except ValueError:
            continue
    return events


def parse_hermes_stream_output(
    stdout: str, stderr: str, returncode: int, wall_s: float, model: str
) -> HarnessResult:
    """Parse ``hermes chat --format stream-json`` NDJSON or plain-text fallback."""
    text_chunks: list[str] = []
    result_event: dict[str, Any] | None = None
    turns = 0

    for event in _iter_json_events(stdout):
        etype = event.get("type")
        if etype == "text" and event.get("text"):
            text_chunks.append(str(event["text"]))
        elif etype == "tool_use":
            turns += 1
        elif etype == "result":
            result_event = event

    if result_event is not None:
        raw_tokens = result_event.get("tokens")
        tokens: dict[str, Any] = raw_tokens if isinstance(raw_tokens, dict) else {}
        inp = _safe_int(tokens.get("input"))
        out = _safe_int(tokens.get("output"))
        cache_r = _safe_int(tokens.get("cache_read"))
        cache_w = _safe_int(tokens.get("cache_write"))
        raw_total = _safe_int(tokens.get("total"))
        input_includes_cache = raw_total <= 0 or raw_total <= inp + out
        total = raw_total or (inp + out)
        uncached_inp = max(0, inp - cache_r - cache_w) if input_includes_cache else inp
        cost = _safe_float(result_event.get("cost")) or _safe_float(tokens.get("cost"))
        dur_ms = result_event.get("duration_ms")
        dur_s = (
            round(float(dur_ms) / 1000.0, 4)
            if isinstance(dur_ms, (int, float)) and dur_ms > 0
            else wall_s
        )
        exit_code = (
            int(result_event["exit_code"])
            if isinstance(result_event.get("exit_code"), int)
            else returncode
        )
        err = result_event.get("error")
        status = "ok" if exit_code == 0 and not err else "error"
        return HarnessResult(
            harness="hermes",
            model=model,
            status=status,
            duration_s=dur_s,
            input_tokens=uncached_inp,
            output_tokens=out,
            cache_read_tokens=cache_r,
            cache_write_tokens=cache_w,
            total_tokens=total,
            cache_hit_ratio=compute_cache_hit_ratio(
                inp, cache_r, input_includes_cache=input_includes_cache
            ),
            cost_usd=round(cost, 6),
            turns=turns,
            text=str(result_event.get("text") or "".join(text_chunks)),
            error=str(err) if err else None,
            exit_code=exit_code,
        )

    status = "ok" if returncode == 0 else "error"
    err_msg = None if status == "ok" else (stderr.strip() or f"Exit code {returncode}")
    return HarnessResult(
        harness="hermes",
        model=model,
        status=status,
        duration_s=wall_s,
        turns=turns,
        text="".join(text_chunks) if text_chunks else stdout.strip(),
        error=err_msg,
        exit_code=returncode,
    )


_HERMES_COPY_FILES = ("config.yaml", ".env", "auth.json")
_HERMES_SYMLINK_DIRS = ("tools", "bin", "installs")


def _resolve_hermes_source_home() -> Path:
    """Resolve the user's Hermes home directory without mutating it."""
    configured = os.environ.get("HERMES_HOME", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".hermes"


def _prepare_isolated_hermes_home(source_home: Path, target_home: Path) -> None:
    """Populate an ephemeral HERMES_HOME with read-only config/auth copies and tool symlinks."""
    if not source_home.is_dir():
        return
    for filename in _HERMES_COPY_FILES:
        src = source_home / filename
        if src.is_file():
            dst = target_home / filename
            shutil.copy2(src, dst)
            os.chmod(dst, 0o400)
    for dirname in _HERMES_SYMLINK_DIRS:
        src = source_home / dirname
        if src.is_dir():
            os.symlink(src, target_home / dirname)


def _build_hermes_env(hermes_home: Path) -> dict[str, str]:
    """Build an isolated subprocess environment for Hermes benchmark runs."""
    env = os.environ.copy()
    env["HERMES_HOME"] = str(hermes_home)
    env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    return env


def run_hermes_harness(
    workdir: Path,
    prompt: str,
    model: str = DEFAULT_MODEL,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    provider: str = DEFAULT_HERMES_PROVIDER,
    max_turns: int = DEFAULT_MAX_TURNS,
    toolsets: str | None = None,
    source_hermes_home: Path | None = None,
) -> HarnessResult:
    """Run one task via ``hermes chat`` one-shot stream-json mode in an isolated HERMES_HOME."""
    cmd = [
        "hermes",
        "chat",
        "-q",
        prompt,
        "--oneshot",
        "-Q",
        "--model",
        model,
        "--provider",
        provider,
        "--format",
        "stream-json",
        "--yolo",
        "--max-turns",
        str(int(max_turns)),
    ]
    if toolsets:
        cmd.extend(["--toolsets", toolsets])
    src_home = source_hermes_home or _resolve_hermes_source_home()
    with tempfile.TemporaryDirectory(prefix="hermes_home_") as tmp_home:
        isolated_home = Path(tmp_home)
        _prepare_isolated_hermes_home(src_home, isolated_home)
        env = _build_hermes_env(isolated_home)
        proc, wall_s, err, exec_status = _exec_harness_command(
            cmd, cwd=workdir, timeout=timeout, env=env
        )
    if proc is None:
        return HarnessResult(
            harness="hermes",
            model=model,
            status=exec_status,
            duration_s=wall_s,
            error=err,
            exit_code=124 if exec_status == "timeout" else 127,
        )
    return parse_hermes_stream_output(
        proc.stdout, proc.stderr, proc.returncode, wall_s, model
    )


def parse_opencode_output(
    stdout: str, stderr: str, returncode: int, wall_s: float, model: str
) -> HarnessResult:
    """Parse ``opencode run --format json`` NDJSON events with safe text fallback."""
    text_chunks: list[str] = []
    inp = 0
    out = 0
    cache_r = 0
    cache_w = 0
    cost = 0.0
    turns = 0
    errors: list[str] = []

    for event in _iter_json_events(stdout):
        raw_part = event.get("part")
        part: dict[str, Any] = raw_part if isinstance(raw_part, dict) else {}
        etype = event.get("type")
        if etype == "text":
            txt = part.get("text") or event.get("text")
            if txt:
                text_chunks.append(str(txt))
        elif etype == "error":
            err_val = event.get("error") or part.get("message") or "opencode error"
            errors.append(str(err_val))
        elif etype == "step_finish":
            turns += 1
            tokens = (
                part.get("tokens")
                if isinstance(part.get("tokens"), dict)
                else event.get("tokens")
            )
            if isinstance(tokens, dict):
                inp += _safe_int(tokens.get("input"))
                out += _safe_int(tokens.get("output"))
                raw_cache = tokens.get("cache")
                cache: dict[str, Any] = raw_cache if isinstance(raw_cache, dict) else {}
                cache_r += _safe_int(cache.get("read")) or _safe_int(
                    tokens.get("cache_read")
                )
                cache_w += _safe_int(cache.get("write")) or _safe_int(
                    tokens.get("cache_write")
                )
            cost += _safe_float(part.get("cost")) or _safe_float(event.get("cost"))

    status = "ok" if returncode == 0 and not errors else "error"
    err_msg = (
        "; ".join(errors)
        if errors
        else (None if status == "ok" else (stderr.strip() or f"Exit code {returncode}"))
    )
    return HarnessResult(
        harness="opencode",
        model=model,
        status=status,
        duration_s=wall_s,
        input_tokens=inp,
        output_tokens=out,
        cache_read_tokens=cache_r,
        cache_write_tokens=cache_w,
        total_tokens=inp + out,
        cache_hit_ratio=compute_cache_hit_ratio(inp, cache_r),
        cost_usd=round(cost, 6),
        turns=turns,
        text="".join(text_chunks) if text_chunks else stdout.strip(),
        error=err_msg,
        exit_code=returncode,
    )


def run_opencode_harness(
    workdir: Path,
    prompt: str,
    model: str = DEFAULT_MODEL,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> HarnessResult:
    """Run one task via ``opencode run --format json``."""
    cmd = ["opencode", "run", "--format", "json", "--model", model, prompt]
    proc, wall_s, err, exec_status = _exec_harness_command(
        cmd, cwd=workdir, timeout=timeout
    )
    if proc is None:
        return HarnessResult(
            harness="opencode",
            model=model,
            status=exec_status,
            duration_s=wall_s,
            error=err,
            exit_code=124 if exec_status == "timeout" else 127,
        )
    return parse_opencode_output(
        proc.stdout, proc.stderr, proc.returncode, wall_s, model
    )


def _resolve_freehand_api_key(env_file: Path | None = None) -> str:
    """Resolve an API key for FreeHand without touching unrelated secrets."""
    for var in ("FREEHAND_API_KEY", "ROUTER_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    candidate = env_file or Path(
        os.environ.get("ROUTER_ENV_FILE", DEFAULT_ROUTER_ENV_FILE)
    )
    if candidate.is_file():
        for raw_line in candidate.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines():
            line = raw_line.strip()
            if line.startswith("ROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return ""


def _build_freehand_env(home_dir: Path, api_key: str) -> dict[str, str]:
    """Build a minimal scrubbed environment for an isolated FreeHand run."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(home_dir),
        "USER": os.environ.get("USER", "boy"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    ca_bundle = os.environ.get("SSL_CERT_FILE", DEFAULT_FREEHAND_CA_BUNDLE)
    if ca_bundle and Path(ca_bundle).is_file():
        env["SSL_CERT_FILE"] = ca_bundle
    if api_key:
        env["FREEHAND_API_KEY"] = api_key
    return env


def parse_freehand_output(
    stdout: str, stderr: str, returncode: int, wall_s: float, model: str
) -> HarnessResult:
    """Parse ``freehand -p --json`` NDJSON events with safe fallback."""
    text_chunks: list[str] = []
    result_event: dict[str, Any] | None = None
    model_calls = 0
    errors: list[str] = []

    for event in _iter_json_events(stdout):
        etype = event.get("type")
        if etype == "text" and event.get("delta"):
            text_chunks.append(str(event["delta"]))
        elif etype == "model_call":
            model_calls += 1
        elif etype == "error":
            errors.append(
                str(event.get("error") or event.get("message") or "freehand error")
            )
        elif etype == "result":
            result_event = event

    if result_event is not None:
        raw_usage = result_event.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        inp = _safe_int(usage.get("input_tokens"))
        out = _safe_int(usage.get("output_tokens"))
        cache_r = _safe_int(usage.get("cached_tokens"))
        cache_w = _safe_int(usage.get("cache_write_tokens"))
        input_includes_cache = inp >= cache_r
        uncached_inp = max(0, inp - cache_r - cache_w) if input_includes_cache else inp
        total = uncached_inp + out + cache_r + cache_w
        cost = _safe_float(usage.get("cost_usd"))
        turns = _safe_int(usage.get("model_calls")) or model_calls
        r_status = result_event.get("status")
        err = result_event.get("error")
        if err:
            errors.append(str(err))
        ok_status = r_status in (None, "done", "ok")
        status = "ok" if returncode == 0 and not errors and ok_status else "error"
        err_msg = (
            "; ".join(errors)
            if errors
            else (
                None
                if status == "ok"
                else (
                    stderr.strip() or f"FreeHand status={r_status} (exit {returncode})"
                )
            )
        )
        return HarnessResult(
            harness="freehand",
            model=str(result_event.get("model") or model),
            status=status,
            duration_s=wall_s,
            input_tokens=uncached_inp,
            output_tokens=out,
            cache_read_tokens=cache_r,
            cache_write_tokens=cache_w,
            total_tokens=total,
            cache_hit_ratio=compute_cache_hit_ratio(
                inp, cache_r, input_includes_cache=input_includes_cache
            ),
            cost_usd=round(cost, 6),
            turns=turns,
            text=str(result_event.get("summary") or "".join(text_chunks)),
            error=err_msg,
            exit_code=returncode,
        )

    status = "ok" if returncode == 0 and not errors else "error"
    err_msg = (
        "; ".join(errors)
        if errors
        else (None if status == "ok" else (stderr.strip() or f"Exit code {returncode}"))
    )
    return HarnessResult(
        harness="freehand",
        model=model,
        status=status,
        duration_s=wall_s,
        turns=model_calls,
        text="".join(text_chunks) if text_chunks else stdout.strip(),
        error=err_msg,
        exit_code=returncode,
    )


def run_freehand_harness(
    workdir: Path,
    prompt: str,
    model: str = DEFAULT_MODEL,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    api_base: str = DEFAULT_FREEHAND_API_BASE,
) -> HarnessResult:
    """Run one task via isolated ``freehand -p --json`` against LiteLLM/OpenAI."""
    binary = os.environ.get("FREEHAND_BIN") or shutil.which("freehand") or "freehand"
    api_key = _resolve_freehand_api_key()
    with tempfile.TemporaryDirectory(prefix="freehand_home_") as tmp_home:
        env = _build_freehand_env(Path(tmp_home), api_key)
        cmd = [
            binary,
            "-p",
            prompt,
            "--json",
            "--provider",
            "openai-chat",
            "--api-base",
            api_base,
            "--api-key-env",
            "FREEHAND_API_KEY",
            "--model",
            model,
        ]
        proc, wall_s, err, exec_status = _exec_harness_command(
            cmd, cwd=workdir, timeout=timeout, env=env
        )
    if proc is None:
        return HarnessResult(
            harness="freehand",
            model=model,
            status=exec_status,
            duration_s=wall_s,
            error=err,
            exit_code=124 if exec_status == "timeout" else 127,
        )
    return parse_freehand_output(
        proc.stdout, proc.stderr, proc.returncode, wall_s, model
    )


def _resolve_goose_api_key(env_file: Path | None = None) -> str:
    """Resolve an API key for Goose from env vars or the router .env file."""
    for var in ("GOOSE_API_KEY", "OPENAI_API_KEY", "ROUTER_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return _resolve_freehand_api_key(env_file)


def _build_goose_env(
    home_dir: Path,
    api_key: str,
    *,
    model: str,
    api_host: str,
) -> dict[str, str]:
    """Build an isolated subprocess environment for Goose CLI benchmark runs."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(home_dir),
        "XDG_CONFIG_HOME": str(home_dir / ".config"),
        "XDG_DATA_HOME": str(home_dir / ".local" / "share"),
        "XDG_STATE_HOME": str(home_dir / ".local" / "state"),
        "USER": os.environ.get("USER", "boy"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "GOOSE_PROVIDER": "openai",
        "GOOSE_MODEL": model,
        "OPENAI_HOST": api_host.rstrip("/"),
        "OPENAI_BASE_PATH": "v1/chat/completions",
    }
    ca_bundle = os.environ.get("SSL_CERT_FILE", DEFAULT_FREEHAND_CA_BUNDLE)
    if ca_bundle and Path(ca_bundle).is_file():
        env["SSL_CERT_FILE"] = ca_bundle
        env["REQUESTS_CA_BUNDLE"] = ca_bundle
    if api_key:
        env["OPENAI_API_KEY"] = api_key
    return env


def parse_goose_output(
    stdout: str, stderr: str, returncode: int, wall_s: float, model: str
) -> HarnessResult:
    """Parse ``goose run --output-format stream-json`` NDJSON events with safe fallback."""
    assistant_ids: set[str] = set()
    turn_transitions = 0
    last_role: str | None = None
    text_chunks: list[str] = []
    errors: list[str] = []
    complete_event: dict[str, Any] | None = None

    for event in _iter_json_events(stdout):
        etype = event.get("type")
        if etype == "message":
            msg = event.get("message")
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            mid = msg.get("id")
            if role == "assistant":
                if isinstance(mid, str) and mid:
                    assistant_ids.add(mid)
                if last_role != "assistant":
                    turn_transitions += 1
            if isinstance(role, str):
                last_role = role
            content = msg.get("content")
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    itype = item.get("type")
                    if itype == "text" and item.get("text"):
                        text_chunks.append(str(item["text"]))
                    elif itype == "error":
                        errors.append(str(item.get("message") or item))
        elif etype == "error":
            errors.append(
                str(event.get("error") or event.get("message") or "goose error")
            )
        elif etype == "complete":
            complete_event = event

    turns = len(assistant_ids) if assistant_ids else turn_transitions
    inp = _safe_int(complete_event.get("input_tokens")) if complete_event else 0
    out = _safe_int(complete_event.get("output_tokens")) if complete_event else 0
    cache_r = (
        _safe_int(complete_event.get("cache_read_input_tokens"))
        if complete_event
        else 0
    )
    cache_w = (
        _safe_int(complete_event.get("cache_write_input_tokens"))
        if complete_event
        else 0
    )
    raw_total = _safe_int(complete_event.get("total_tokens")) if complete_event else 0
    cost = _safe_float(complete_event.get("cost_usd")) if complete_event else 0.0
    input_includes_cache = inp >= cache_r
    uncached_inp = max(0, inp - cache_r - cache_w) if input_includes_cache else inp
    total = raw_total or (uncached_inp + out + cache_r + cache_w)

    status = "ok" if returncode == 0 and not errors else "error"
    err_msg = (
        "; ".join(errors)
        if errors
        else (None if status == "ok" else (stderr.strip() or f"Exit code {returncode}"))
    )
    return HarnessResult(
        harness="goose",
        model=model,
        status=status,
        duration_s=wall_s,
        input_tokens=uncached_inp,
        output_tokens=out,
        cache_read_tokens=cache_r,
        cache_write_tokens=cache_w,
        total_tokens=total,
        cache_hit_ratio=compute_cache_hit_ratio(
            inp, cache_r, input_includes_cache=input_includes_cache
        ),
        cost_usd=round(cost, 6),
        turns=turns,
        text="".join(text_chunks) if text_chunks else stdout.strip(),
        error=err_msg,
        exit_code=returncode,
    )


def run_goose_harness(
    workdir: Path,
    prompt: str,
    model: str = DEFAULT_MODEL,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    max_turns: int = DEFAULT_MAX_TURNS,
    api_host: str = DEFAULT_GOOSE_API_HOST,
) -> HarnessResult:
    """Run one task via isolated ``goose run --output-format stream-json``."""
    binary = os.environ.get("GOOSE_BIN") or shutil.which("goose") or "goose"
    api_key = _resolve_goose_api_key()
    with tempfile.TemporaryDirectory(prefix="goose_home_") as tmp_home:
        env = _build_goose_env(Path(tmp_home), api_key, model=model, api_host=api_host)
        cmd = [
            binary,
            "run",
            "--no-session",
            "--output-format",
            "stream-json",
            "--max-turns",
            str(int(max_turns)),
            "-t",
            prompt,
        ]
        proc, wall_s, err, exec_status = _exec_harness_command(
            cmd, cwd=workdir, timeout=timeout, env=env
        )
    if proc is None:
        return HarnessResult(
            harness="goose",
            model=model,
            status=exec_status,
            duration_s=wall_s,
            error=err,
            exit_code=124 if exec_status == "timeout" else 127,
        )
    return parse_goose_output(proc.stdout, proc.stderr, proc.returncode, wall_s, model)


HARNESS_ADAPTERS: dict[str, HarnessSpec] = {
    "pi": HarnessSpec(name="pi", runner=run_pi_harness),
    "hermes": HarnessSpec(name="hermes", runner=run_hermes_harness),
    "opencode": HarnessSpec(name="opencode", runner=run_opencode_harness),
    "freehand": HarnessSpec(name="freehand", runner=run_freehand_harness),
    "goose": HarnessSpec(name="goose", runner=run_goose_harness),
}


# ---------------------------------------------------------------------------
# Metrics Aggregation, Reporting & Optional Langfuse Recording
# ---------------------------------------------------------------------------


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute unbiased pass@k = 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return round(1.0 - math.comb(n - c, k) / math.comb(n, k), 4)


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def summarize_records(records: list[RunRecord], repeats: int) -> dict[str, Any]:
    """Aggregate pass@1, pass@k, latency, token, cache hit, and cost statistics."""
    by_harness: dict[str, dict[str, Any]] = {}
    harnesses = sorted({r.harness for r in records})

    for harness in harnesses:
        h_recs = [r for r in records if r.harness == harness]
        tasks = sorted({r.task for r in h_recs})
        per_task: dict[str, dict[str, Any]] = {}
        pass_at_1_vals: list[float] = []
        pass_at_k_vals: list[float] = []

        for task_name in tasks:
            t_recs = [r for r in h_recs if r.task == task_name]
            n = len(t_recs)
            c = sum(1 for r in t_recs if r.passed)
            p1 = estimate_pass_at_k(n, c, 1)
            pk = estimate_pass_at_k(n, c, min(repeats, n))
            pass_at_1_vals.append(p1)
            pass_at_k_vals.append(pk)
            per_task[task_name] = {
                "runs": n,
                "passed": c,
                "pass_at_1": p1,
                f"pass_at_{repeats}": pk,
                "mean_duration_s": _mean([r.duration_s for r in t_recs]),
                "mean_total_tokens": _mean([float(r.total_tokens) for r in t_recs]),
                "mean_cache_hit_ratio": _mean([r.cache_hit_ratio for r in t_recs]),
                "total_cost_usd": round(sum(r.cost_usd for r in t_recs), 6),
            }

        by_harness[harness] = {
            "runs": len(h_recs),
            "passed": sum(1 for r in h_recs if r.passed),
            "pass_at_1": _mean(pass_at_1_vals),
            f"pass_at_{repeats}": _mean(pass_at_k_vals),
            "mean_duration_s": _mean([r.duration_s for r in h_recs]),
            "mean_input_tokens": _mean([float(r.input_tokens) for r in h_recs]),
            "mean_output_tokens": _mean([float(r.output_tokens) for r in h_recs]),
            "mean_total_tokens": _mean([float(r.total_tokens) for r in h_recs]),
            "mean_cache_hit_ratio": _mean([r.cache_hit_ratio for r in h_recs]),
            "total_cost_usd": round(sum(r.cost_usd for r in h_recs), 6),
            "tasks": per_task,
        }

    return {"repeats": repeats, "by_harness": by_harness}


def format_markdown_report(payload: dict[str, Any]) -> str:
    """Render benchmark summary and per-task details as Markdown."""
    meta = payload["metadata"]
    summary = payload["summary"]
    repeats = summary["repeats"]
    k_key = f"pass_at_{repeats}"

    lines = [
        "# Homelab Agentic Coding Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: {meta['timestamp']}",
        f"- **Model**: `{meta['model']}`",
        f"- **Repeats (k)**: {repeats}",
        f"- **Tasks**: {', '.join(meta['tasks'])}",
        f"- **Harnesses**: {', '.join(meta['harnesses'])}",
        "",
        "## Summary by Harness",
        "",
        f"| Harness | Passed | pass@1 | pass@{repeats} | Mean Duration (s) | Mean Tokens | Cache Hit Ratio | Total Cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for harness, stats in summary["by_harness"].items():
        lines.append(
            f"| `{harness}` | {stats['passed']}/{stats['runs']} | "
            f"{stats['pass_at_1']:.2%} | {stats[k_key]:.2%} | "
            f"{stats['mean_duration_s']:.2f} | {stats['mean_total_tokens']:.0f} | "
            f"{stats['mean_cache_hit_ratio']:.2%} | ${stats['total_cost_usd']:.4f} |"
        )

    lines.extend(["", "## Per-Task Breakdown", ""])
    lines.append(
        f"| Harness | Task | Passed | pass@1 | pass@{repeats} | Mean Duration (s) | Mean Tokens |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for harness, stats in summary["by_harness"].items():
        for task_name, t_stats in stats["tasks"].items():
            lines.append(
                f"| `{harness}` | `{task_name}` | {t_stats['passed']}/{t_stats['runs']} | "
                f"{t_stats['pass_at_1']:.2%} | {t_stats[k_key]:.2%} | "
                f"{t_stats['mean_duration_s']:.2f} | {t_stats['mean_total_tokens']:.0f} |"
            )

    return "\n".join(lines) + "\n"


def record_langfuse_results(
    payload: dict[str, Any], *, dataset_name: str = "homelab-harness-bench"
) -> dict[str, Any]:
    """Opt-in helper to record benchmark scores in Langfuse when configured."""
    if not (
        os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")
    ):
        return {"recorded": False, "reason": "LANGFUSE_PUBLIC_KEY/SECRET_KEY not set"}

    try:
        from langfuse import Langfuse
    except ImportError:
        return {"recorded": False, "reason": "langfuse package not installed"}

    try:
        client = Langfuse()
        summary = payload["summary"]["by_harness"]
        for harness, stats in summary.items():
            with client.start_as_current_observation(
                as_type="span",
                name=f"{dataset_name}:{harness}",
                metadata=payload["metadata"],
                output=stats,
            ) as span:
                span.score_trace(name="pass_at_1", value=float(stats["pass_at_1"]))
                span.score_trace(
                    name="mean_duration_s", value=float(stats["mean_duration_s"])
                )
        client.flush()
        return {"recorded": True, "harnesses": list(summary)}
    except Exception as exc:
        return {"recorded": False, "reason": str(exc)}


# ---------------------------------------------------------------------------
# Benchmark Orchestrator & CLI
# ---------------------------------------------------------------------------


def _resolve_selection(raw: str, available: dict[str, Any], kind: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(available)
    chosen = [item.strip() for item in raw.split(",") if item.strip()]
    if not chosen:
        raise ValueError(f"At least one {kind} must be selected")
    unknown = [item for item in chosen if item not in available]
    if unknown:
        raise ValueError(f"Unknown {kind}(s): {', '.join(unknown)}")
    return chosen


def run_benchmark_suite(
    *,
    tasks: list[str] | None = None,
    harnesses: list[str] | None = None,
    model: str = DEFAULT_MODEL,
    repeats: int = DEFAULT_REPEATS,
    timeout: float = DEFAULT_TIMEOUT,
    output_dir: Path | str = Path("benchmark_results/homelab_harness"),
    hermes_provider: str = DEFAULT_HERMES_PROVIDER,
    max_turns: int = DEFAULT_MAX_TURNS,
    lock_wait: int = DEFAULT_LOCK_WAIT,
    keep_workspaces: bool = False,
    enable_langfuse: bool = False,
) -> dict[str, Any]:
    """Execute tasks x harnesses x repeats, grade deterministically, and write reports."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    selected_tasks = tasks if tasks is not None else list(TASKS)
    selected_harnesses = harnesses if harnesses is not None else list(DEFAULT_HARNESSES)

    for t in selected_tasks:
        if t not in TASKS:
            raise ValueError(f"Unknown task: {t}")
    for h in selected_harnesses:
        if h not in HARNESS_ADAPTERS:
            raise ValueError(f"Unknown harness: {h}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if keep_workspaces:
        work_base = out_path / "workspaces"
        work_base.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="homelab_bench_")
        work_base = Path(temp_ctx.name)

    records: list[RunRecord] = []
    try:
        for task_name in selected_tasks:
            task = TASKS[task_name]
            for harness_name in selected_harnesses:
                adapter = HARNESS_ADAPTERS[harness_name]
                for rep in range(1, repeats + 1):
                    work_id = f"{task_name}__{harness_name}__r{rep}"
                    ws = materialize_workspace(task, work_base, work_id=work_id)

                    kwargs: dict[str, Any] = {"timeout": timeout}
                    if harness_name == "pi":
                        kwargs["lock_wait"] = lock_wait
                    elif harness_name == "hermes":
                        kwargs["provider"] = hermes_provider
                        kwargs["max_turns"] = max_turns
                    elif harness_name == "goose":
                        kwargs["max_turns"] = max_turns

                    h_res = adapter.runner(ws.repo_dir, task.prompt, model, **kwargs)
                    g_res = grade_workspace(ws.repo_dir, ws.verifier_dir)

                    records.append(
                        RunRecord(
                            task=task_name,
                            harness=harness_name,
                            model=model,
                            repeat=rep,
                            passed=g_res.passed,
                            harness_status=h_res.status,
                            duration_s=h_res.duration_s,
                            grade_duration_s=g_res.duration_s,
                            input_tokens=h_res.input_tokens,
                            output_tokens=h_res.output_tokens,
                            cache_read_tokens=h_res.cache_read_tokens,
                            cache_write_tokens=h_res.cache_write_tokens,
                            total_tokens=h_res.total_tokens,
                            cache_hit_ratio=h_res.cache_hit_ratio,
                            cost_usd=h_res.cost_usd,
                            turns=h_res.turns,
                            error=h_res.error,
                            grade_output=(g_res.stdout or g_res.stderr).strip()[:1000],
                        )
                    )
    finally:
        if temp_ctx is not None:
            shutil.rmtree(work_base, ignore_errors=True)
            temp_ctx.cleanup()

    payload: dict[str, Any] = {
        "schema_version": HARNESS_BENCH_SCHEMA_VERSION,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "repeats": repeats,
            "tasks": selected_tasks,
            "harnesses": selected_harnesses,
        },
        "summary": summarize_records(records, repeats),
        "runs": [asdict(r) for r in records],
    }

    if enable_langfuse:
        payload["langfuse"] = record_langfuse_results(payload)

    (out_path / "results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (out_path / "report.md").write_text(
        format_markdown_report(payload), encoding="utf-8"
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run local Homelab Agentic Coding Benchmark across pi, hermes, opencode, freehand, and goose."
    )
    parser.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated task names or 'all' (default: all)",
    )
    parser.add_argument(
        "--harnesses",
        default="pi",
        help="Comma-separated harnesses (pi, hermes, opencode, freehand, goose) or 'all' (default: pi)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name/alias")
    parser.add_argument(
        "--repeats",
        "-k",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Repeats per task/harness (default: {DEFAULT_REPEATS})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help=f"Per-run harness timeout in seconds (default: {DEFAULT_TIMEOUT})",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmark_results/homelab_harness",
        help="Directory for results.json and report.md",
    )
    parser.add_argument(
        "--hermes-provider",
        default=DEFAULT_HERMES_PROVIDER,
        help=f"Hermes provider flag (default: {DEFAULT_HERMES_PROVIDER})",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help=f"Max turns for hermes (default: {DEFAULT_MAX_TURNS})",
    )
    parser.add_argument(
        "--lock-wait",
        type=int,
        default=DEFAULT_LOCK_WAIT,
        help=f"Lock wait seconds for pi (default: {DEFAULT_LOCK_WAIT})",
    )
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help="Retain ephemeral workspaces under output-dir/workspaces",
    )
    parser.add_argument(
        "--langfuse",
        action="store_true",
        help="Opt-in Langfuse score recording (skipped cleanly if unconfigured)",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="List available benchmark tasks and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_tasks:
        for name, task in TASKS.items():
            print(f"{name}: {task.description}")
        return 0

    try:
        tasks = _resolve_selection(args.tasks, TASKS, "task")
        harnesses = _resolve_selection(args.harnesses, HARNESS_ADAPTERS, "harness")
        payload = run_benchmark_suite(
            tasks=tasks,
            harnesses=harnesses,
            model=args.model,
            repeats=args.repeats,
            timeout=args.timeout,
            output_dir=args.output_dir,
            hermes_provider=args.hermes_provider,
            max_turns=args.max_turns,
            lock_wait=args.lock_wait,
            keep_workspaces=args.keep_workspaces,
            enable_langfuse=args.langfuse,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(format_markdown_report(payload), end="")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
