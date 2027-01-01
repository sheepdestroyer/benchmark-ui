"""Unit tests for eval_candidate.py (100% statement and branch coverage)."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import bench_ocr
import build_eval_fixtures as bef
import eval_candidate as ec


class _FakeResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def __iter__(self):
        return iter(self._lines)


def test_profiles_fast_mode_uses_low_reasoning_for_glimmer_and_nemochonk() -> None:
    assert ec.PROFILES["glimmer"]["fast"]["reasoning_effort"] == "low"
    assert ec.PROFILES["nemochonk"]["fast"]["reasoning_effort"] == "low"
    assert ec.PROFILES["qwen"]["fast"]["chat_template_kwargs"] == {
        "enable_thinking": False
    }


def test_ensure_eval_fixtures_builds_only_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_calls: list[Path] = []
    mrcr_calls: list[Path] = []

    def fake_ocr(path: Path | str) -> dict[str, Any]:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        (p / "gold.json").write_text('{"agreed": []}', encoding="utf-8")
        (p / "manifest.json").write_text('{"pages": []}', encoding="utf-8")
        ocr_calls.append(p)
        return {"ocr_dir": str(p), "pages": 0}

    def fake_mrcr(path: Path | str) -> dict[str, Any]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("[]", encoding="utf-8")
        mrcr_calls.append(p)
        return {"mrcr_path": str(p), "tasks": 0, "size_bytes": 2}

    monkeypatch.setattr(bef, "build_ocr_gold", fake_ocr)
    monkeypatch.setattr(bef, "build_mrcr_tasks", fake_mrcr)

    # Skipped when neither needed
    ec.ensure_eval_fixtures(tmp_path / "none", need_ocr=False, need_mrcr=False)
    assert ocr_calls == []
    assert mrcr_calls == []

    # Builds both when missing
    fdir = tmp_path / "full"
    assert ec.ensure_eval_fixtures(fdir, need_ocr=True, need_mrcr=True) == fdir
    assert len(ocr_calls) == 1
    assert len(mrcr_calls) == 1

    # Reuses existing fixtures without rebuilding
    ec.ensure_eval_fixtures(fdir, need_ocr=True, need_mrcr=True)
    assert len(ocr_calls) == 1
    assert len(mrcr_calls) == 1

    # Rebuilds OCR if manifest.json is missing while gold.json exists
    (fdir / "ocr_gold" / "manifest.json").unlink()
    ec.ensure_eval_fixtures(fdir, need_ocr=True, need_mrcr=True)
    assert len(ocr_calls) == 2
    assert len(mrcr_calls) == 1


def test_post_chat_stream_sse_parsing_auth_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_reqs: list[urllib.request.Request] = []
    sse_lines = [
        b"\n",
        b": keepalive\n",
        b"data: {not json\n",
        b'data: {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 25, "prompt_tokens_details": {"cached_tokens": 80}, "completion_tokens_details": {"reasoning_tokens": 10}}, "timings": {"prompt_per_second": 500.0, "predicted_per_second": 42.5}}\n',
        b'data: {"choices": [{"delta": {"reasoning_content": "step1"}}]}\n',
        b'data: {"choices": [{"delta": {"reasoning": " step2"}}]}\n',
        b'data: {"choices": [{"delta": {"content": "hello "}}]}\n',
        b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "read_"}}]}}]}\n',
        b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "file", "arguments": "{\\"p\\": "}}, {"index": 0, "function": {}}]}}]}\n',
        b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\\"ok\\"}"}}]}, "finish_reason": "tool_calls"}]}\n',
        b"data: [DONE]\n",
    ]

    def fake_urlopen(req: urllib.request.Request, timeout: float = 300.0):
        captured_reqs.append(req)
        return _FakeResponse(sse_lines)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    res = ec.post_chat_stream(
        "http://127.0.0.1:8087/",
        {"model": "m", "messages": []},
        api_key=" tok-123 ",
    )
    assert res["ok"] is True
    assert res["content"] == "hello "
    assert res["reasoning"] == "step1 step2"
    assert res["finish_reason"] == "tool_calls"
    assert res["prompt_tokens"] == 120
    assert res["completion_tokens"] == 25
    assert res["reasoning_tokens"] == 10
    assert res["cached_tokens"] == 80
    assert res["prefill_tok_s"] == 500.0
    assert res["decode_tok_s"] == 42.5
    assert res["tool_calls"] == [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"p": "ok"}'},
        }
    ]
    assert captured_reqs[-1].get_header("Authorization") == "Bearer tok-123"

    # Empty EOF stream (no DONE, no tokens, no auth header, fallback zero speeds)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=300.0: captured_reqs.append(req) or _FakeResponse([]),
    )
    empty = ec.post_chat_stream(
        "http://127.0.0.1:8087",
        {"model": "m", "messages": []},
        api_key="   ",
    )
    assert empty["ok"] is True
    assert empty["content"] == ""
    assert empty["prefill_tok_s"] == 0.0
    assert empty["decode_tok_s"] == 0.0
    assert captured_reqs[-1].get_header("Authorization") is None

    # Stream without timings computes speeds from usage + stream wall/ttft
    no_timings_lines = [
        b'data: {"choices": [{"delta": {"content": "a"}}]}\n',
        b'data: {"choices": [{"delta": {"content": "b"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 5}}\n',
        b"data: [DONE]\n",
    ]
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=300.0: _FakeResponse(no_timings_lines),
    )
    computed = ec.post_chat_stream(
        "http://127.0.0.1:8087", {"model": "m", "messages": []}
    )
    assert computed["ok"] is True
    assert computed["prefill_tok_s"] > 0
    assert computed["decode_tok_s"] > 0

    # HTTP error
    def raise_http(req: Any, timeout: float = 300.0) -> Any:
        raise urllib.error.HTTPError(
            req.full_url, 502, "Bad Gateway", {}, io.BytesIO(b"upstream down")
        )

    monkeypatch.setattr(urllib.request, "urlopen", raise_http)
    http_err = ec.post_chat_stream(
        "http://127.0.0.1:8087", {"model": "m", "messages": []}
    )
    assert http_err["ok"] is False
    assert "HTTP 502" in http_err["error"]

    # Generic exception
    monkeypatch.setattr(
        urllib.request, "urlopen", MagicMock(side_effect=TimeoutError("timed out"))
    )
    gen_err = ec.post_chat_stream(
        "http://127.0.0.1:8087", {"model": "m", "messages": []}
    )
    assert gen_err["ok"] is False
    assert "TimeoutError" in gen_err["error"]


def test_bench_speed_and_slots_success_and_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    def fake_stream(
        endpoint: str, payload: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        calls["n"] += 1
        prompt = payload["messages"][0]["content"]
        ttft = 0.25 if "Answer B" in prompt else 1.0
        return {
            "ok": True,
            "prompt_tokens": 1000,
            "completion_tokens": 64,
            "cached_tokens": 900 if "Answer B" in prompt else 0,
            "ttft_s": ttft,
            "wall_s": 2.0,
            "prefill_tok_s": 1000.0,
            "decode_tok_s": 40.0,
        }

    monkeypatch.setattr(ec, "post_chat_stream", fake_stream)
    res = ec.bench_speed_and_slots(
        "http://127.0.0.1:8087",
        "local-llm",
        ec.PROFILES["glimmer"],
        max_parallel=2,
        contexts=[4096, 65536],
        api_key="k",
    )
    assert len(res["curves"]) == 2
    assert res["prefix_cache"]["speedup"] == 4.0
    assert [c["concurrency"] for c in res["concurrency"]] == [1, 2]
    assert res["concurrency"][1]["ok"] == 2

    # Failure mode: cold/warm fails and concurrency requests fail
    monkeypatch.setattr(
        ec,
        "post_chat_stream",
        lambda *a, **k: {"ok": False, "error": "down", "wall_s": 0.1},
    )
    fail_res = ec.bench_speed_and_slots(
        "http://127.0.0.1:8087",
        "local-llm",
        ec.PROFILES["qwen"],
        max_parallel=1,
        contexts=[4096],
    )
    assert fail_res["prefix_cache"]["speedup"] is None
    assert fail_res["concurrency"][0]["ok"] == 0
    assert fail_res["concurrency"][0]["errors"] == 1
    assert fail_res["concurrency"][0]["mean_ttft_s"] is None
    assert fail_res["concurrency"][0]["per_slot_decode_tok_s"] == 0.0


def test_bench_hermes_tools_pass_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            # 1. single_tool
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "1",
                        "function": {
                            "name": "query_logs",
                            "arguments": '{"host": "vps", "query": "status:502", "limit": 20}',
                        },
                    }
                ],
                "wall_s": 0.5,
                "completion_tokens": 20,
                "reasoning_tokens": 5,
            },
            # 2. parallel_two_tools
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "2a",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "/etc/hostname"}',
                        },
                    },
                    {
                        "id": "2b",
                        "function": {
                            "name": "query_logs",
                            "arguments": '{"host": "x570", "query": "level:error"}',
                        },
                    },
                ],
                "wall_s": 0.6,
                "completion_tokens": 30,
                "reasoning_tokens": 10,
            },
            # 3. tool_result_synthesis
            {
                "ok": True,
                "content": "HAProxy returned 503 because backend x570-llm-backend had no server available.",
                "tool_calls": [],
                "wall_s": 0.4,
                "completion_tokens": 25,
                "reasoning_tokens": 4,
            },
            # 4. error_recovery_retry
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "4",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path": "/etc/homelab/SERVICES.md", "start_line": 1}',
                        },
                    }
                ],
                "wall_s": 0.5,
                "completion_tokens": 22,
                "reasoning_tokens": 3,
            },
            # 5. no_tool_refusal
            {
                "ok": True,
                "content": "HTTP 502 Bad Gateway means the proxy received an invalid response from upstream.",
                "tool_calls": [],
                "wall_s": 0.3,
                "completion_tokens": 18,
                "reasoning_tokens": 2,
            },
        ]
    )
    monkeypatch.setattr(ec, "post_chat_stream", lambda *a, **k: next(responses))
    ok_res = ec.bench_hermes_tools(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["glimmer"]
    )
    assert ok_res["passed"] == 5
    assert ok_res["total"] == 5
    assert ok_res["malformed"] == 0
    assert ok_res["raw_leaks"] == 0

    # Failure edges: check_fn exception (JSON list instead of dict), malformed JSON,
    # raw tool tag leak, request failure, and short refusal failure.
    edge_responses = iter(
        [
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "e1",
                        "function": {"name": "query_logs", "arguments": "[1, 2]"},
                    }
                ],
                "wall_s": 0.2,
                "completion_tokens": 5,
                "reasoning_tokens": 0,
            },
            {
                "ok": True,
                "content": "<tool_call>leak",
                "tool_calls": [
                    {
                        "id": "e2",
                        "function": {"name": "read_file", "arguments": "{bad"},
                    }
                ],
                "wall_s": 0.2,
                "completion_tokens": 5,
                "reasoning_tokens": 0,
            },
            {"ok": False, "error": "timeout", "wall_s": 1.0},
            {
                "ok": True,
                "content": "",
                "tool_calls": [],
                "wall_s": 0.1,
                "completion_tokens": 1,
                "reasoning_tokens": 0,
            },
            {
                "ok": True,
                "content": "short",
                "tool_calls": [],
                "wall_s": 0.1,
                "completion_tokens": 1,
                "reasoning_tokens": 0,
            },
        ]
    )
    monkeypatch.setattr(ec, "post_chat_stream", lambda *a, **k: next(edge_responses))
    edge_res = ec.bench_hermes_tools(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["nemochonk"]
    )
    assert edge_res["passed"] == 0
    assert edge_res["malformed"] == 1
    assert edge_res["raw_leaks"] == 1


def test_bench_coding_tasks_pass_and_fail_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solutions = [
        # 1. convex_hull_pareto (fenced)
        "```python\n"
        "def upper_pareto_hull(points):\n"
        "    if not points:\n"
        "        return []\n"
        "    best = {}\n"
        "    for c, s in points:\n"
        "        if c not in best or s > best[c]:\n"
        "            best[c] = s\n"
        "    pts = []\n"
        "    max_s = float('-inf')\n"
        "    for c in sorted(best):\n"
        "        if best[c] > max_s:\n"
        "            pts.append((c, best[c]))\n"
        "            max_s = best[c]\n"
        "    hull = []\n"
        "    for p in pts:\n"
        "        while len(hull) >= 2:\n"
        "            x1, y1 = hull[-2]\n"
        "            x2, y2 = hull[-1]\n"
        "            x3, y3 = p\n"
        "            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) >= 0:\n"
        "                hull.pop()\n"
        "            else:\n"
        "                break\n"
        "        hull.append(p)\n"
        "    return hull\n"
        "```\n",
        # 2. token_bucket_limiter (fenced)
        "```python\n"
        "import time\n"
        "class TokenBucket:\n"
        "    def __init__(self, rate, capacity, clock=time.monotonic):\n"
        "        self.rate = rate\n"
        "        self.capacity = capacity\n"
        "        self.clock = clock\n"
        "        self.tokens = float(capacity)\n"
        "        self.last = clock()\n"
        "    def _refill(self):\n"
        "        now = self.clock()\n"
        "        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)\n"
        "        self.last = now\n"
        "    def _check(self, tokens):\n"
        "        if tokens < 0 or tokens > self.capacity:\n"
        "            raise ValueError('invalid tokens')\n"
        "    def allow(self, tokens=1.0):\n"
        "        self._check(tokens)\n"
        "        self._refill()\n"
        "        if self.tokens >= tokens:\n"
        "            self.tokens -= tokens\n"
        "            return True\n"
        "        return False\n"
        "    def wait_time(self, tokens=1.0):\n"
        "        self._check(tokens)\n"
        "        self._refill()\n"
        "        return 0.0 if self.tokens >= tokens else (tokens - self.tokens) / self.rate\n"
        "```\n",
        # 3. semver_range_match (unfenced raw Python code)
        "def _parse(v):\n"
        "    return tuple(int(x) for x in v.strip().split('.'))\n"
        "def _match_one(v, tok):\n"
        "    if tok.startswith('^'):\n"
        "        M, m, p = _parse(tok[1:])\n"
        "        hi = (M + 1, 0, 0) if M > 0 else ((0, m + 1, 0) if m > 0 else (0, 0, p + 1))\n"
        "        return (M, m, p) <= v < hi\n"
        "    if tok.startswith('~'):\n"
        "        M, m, p = _parse(tok[1:])\n"
        "        return (M, m, p) <= v < (M, m + 1, 0)\n"
        "    for op in ('>=', '<=', '==', '!=', '>', '<'):\n"
        "        if tok.startswith(op):\n"
        "            t = _parse(tok[len(op):])\n"
        "            return {'>=': v >= t, '<=': v <= t, '==': v == t, '!=': v != t, '>': v > t, '<': v < t}[op]\n"
        "    return v == _parse(tok)\n"
        "def satisfies(version, expr):\n"
        "    v = _parse(version)\n"
        "    return any(all(_match_one(v, t) for t in grp.split()) for grp in expr.split('||'))\n",
        # 4. dag_toposort_layers (fenced)
        "```python\n"
        "def parallel_layers(deps):\n"
        "    nodes = set(deps.keys())\n"
        "    for reqs in deps.values():\n"
        "        nodes.update(reqs)\n"
        "    rem = {n: set(deps.get(n, [])) for n in nodes}\n"
        "    layers = []\n"
        "    while rem:\n"
        "        ready = sorted(n for n, r in rem.items() if not r)\n"
        "        if not ready:\n"
        "            raise ValueError('cycle')\n"
        "        layers.append(ready)\n"
        "        for n in ready:\n"
        "            del rem[n]\n"
        "        ready_set = set(ready)\n"
        "        for r in rem.values():\n"
        "            r.difference_update(ready_set)\n"
        "    return layers\n"
        "```\n",
    ]
    seen_max_tokens: list[int] = []
    sol_iter = iter(solutions)

    def fake_stream(
        endpoint: str, payload: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        seen_max_tokens.append(payload["max_tokens"])
        return {
            "ok": True,
            "content": next(sol_iter),
            "wall_s": 1.0,
            "completion_tokens": 100,
            "reasoning_tokens": 20,
        }

    monkeypatch.setattr(ec, "post_chat_stream", fake_stream)
    res = ec.bench_coding_tasks(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["glimmer"]
    )
    assert res["passed"] == 4
    assert res["total"] == 4
    assert seen_max_tokens == [8192, 8192, 8192, 8192]

    # Failure paths: HTTP error + broken code failing pytest
    fail_iter = iter(
        [
            {"ok": False, "error": "HTTP 500", "wall_s": 0.1},
            {
                "ok": True,
                "content": "```python\ndef TokenBucket(*a, **k): raise RuntimeError()\n```",
                "wall_s": 0.2,
                "completion_tokens": 10,
                "reasoning_tokens": 0,
            },
            {"ok": False, "error": "timeout", "wall_s": 0.1},
            {"ok": False, "error": "timeout", "wall_s": 0.1},
        ]
    )
    monkeypatch.setattr(ec, "post_chat_stream", lambda *a, **k: next(fail_iter))
    fail_res = ec.bench_coding_tasks(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["qwen"]
    )
    assert fail_res["passed"] == 0
    assert fail_res["details"][1]["error"]


def test_bench_vision_ocr_all_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cases = [
        {
            "page_id": "p1",
            "stratum": "typed_fr",
            "png_bytes": bench_ocr.minimal_png_bytes(),
            "text": "Bonjour monde",
        },
        {
            "page_id": "p2",
            "stratum": "degraded",
            "png_bytes": bench_ocr.minimal_png_bytes(),
            "text": "Test page",
        },
        {
            "page_id": "p3",
            "stratum": "stamp",
            "png_bytes": bench_ocr.minimal_png_bytes(),
            "text": "Raw fallback",
        },
        {
            "page_id": "p4",
            "stratum": "typed_ja",
            "png_bytes": bench_ocr.minimal_png_bytes(),
            "text": "Err page",
        },
    ]
    monkeypatch.setattr(bench_ocr, "load_ocr_gold_cases", lambda *a, **k: fake_cases)
    runaway_txt = "loop_word_1234 " * 100
    resps = iter(
        [
            {
                "ok": True,
                "content": '```json\n{"text": "Bonjour monde"}\n```',
                "wall_s": 1.2,
                "completion_tokens": 15,
            },
            {
                "ok": True,
                "content": json.dumps({"text": runaway_txt}),
                "wall_s": 2.0,
                "completion_tokens": 200,
            },
            {
                "ok": True,
                "content": "Raw fallback",
                "wall_s": 0.8,
                "completion_tokens": 10,
            },
            {"ok": False, "error": "HTTP 503", "wall_s": 0.5},
        ]
    )
    monkeypatch.setattr(ec, "post_chat_stream", lambda *a, **k: next(resps))
    out = ec.bench_vision_ocr(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["glimmer"], tmp_path
    )
    assert out["pages_run"] == 4
    assert out["pages_scored"] == 3
    assert out["errors"] == 1
    assert out["invalid_json"] == 1
    assert out["runaways"] == 1
    assert out["cer_mean"] is not None

    # All-error case
    monkeypatch.setattr(
        ec,
        "post_chat_stream",
        lambda *a, **k: {"ok": False, "error": "down", "wall_s": 0.1},
    )
    err_out = ec.bench_vision_ocr(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["qwen"], tmp_path
    )
    assert err_out["cer_mean"] is None
    assert err_out["mean_wall_s"] is None


def test_bench_long_context_all_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bef.build_mrcr_tasks(
        tmp_path / "mrcr_tasks.json",
        specs=(
            ("mrcr8-64k-0", 100, 2, 1),
            ("mrcr8-128k-0", 120, 2, 0),
            ("mrcr8-240k-0", 140, 2, 1),
        ),
    )
    tasks = json.loads((tmp_path / "mrcr_tasks.json").read_text(encoding="utf-8"))
    resps = iter(
        [
            {
                "ok": True,
                "content": tasks[0]["target"]["answer"],
                "prompt_tokens": 120,
                "ttft_s": 0.4,
                "wall_s": 0.6,
                "prefill_tok_s": 300.0,
            },
            {
                "ok": True,
                "content": tasks[1]["target"]["prefix"] + "PARTIAL",
                "prompt_tokens": 140,
                "ttft_s": 0.5,
                "wall_s": 0.7,
                "prefill_tok_s": 280.0,
            },
            {"ok": False, "error": "OOM", "wall_s": 0.2},
        ]
    )
    monkeypatch.setattr(ec, "post_chat_stream", lambda *a, **k: next(resps))
    out = ec.bench_long_context(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["glimmer"], tmp_path
    )
    assert out["tasks_run"] == 3
    assert out["errors"] == 1
    assert out["exact_hits"] == 1
    assert out["mrcr_mean"] is not None

    monkeypatch.setattr(
        ec,
        "post_chat_stream",
        lambda *a, **k: {"ok": False, "error": "down", "wall_s": 0.1},
    )
    err_out = ec.bench_long_context(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["qwen"], tmp_path
    )
    assert err_out["mrcr_mean"] is None


def test_bench_hass_pass_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    ok_resps = iter(
        [
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "hass_light_control",
                            "arguments": '{"area": "cuisine", "action": "turn_off"}',
                        }
                    }
                ],
                "ttft_s": 0.1,
                "wall_s": 0.2,
            },
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "hass_light_control",
                            "arguments": '{"area": "salon", "action": "set_brightness", "brightness_pct": 35}',
                        }
                    }
                ],
                "ttft_s": 0.12,
                "wall_s": 0.22,
            },
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "hass_climate_set",
                            "arguments": '{"area": "bureau", "temperature_c": 20.5}',
                        }
                    }
                ],
                "ttft_s": 0.15,
                "wall_s": 0.25,
            },
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "hass_light_control",
                            "arguments": '{"area": "chambre", "action": "turn_on"}',
                        }
                    }
                ],
                "ttft_s": 0.11,
                "wall_s": 0.21,
            },
            {
                "ok": True,
                "content": "La capitale de la France est Paris.",
                "tool_calls": [],
                "ttft_s": 0.09,
                "wall_s": 0.19,
            },
        ]
    )
    monkeypatch.setattr(ec, "post_chat_stream", lambda *a, **k: next(ok_resps))
    ok_out = ec.bench_hass("http://127.0.0.1:8087", "local-llm", ec.PROFILES["glimmer"])
    assert ok_out["passed"] == 5
    assert ok_out["total"] == 5
    assert ok_out["p95_ttft_s"] == 0.15

    # Mixed failure edges: malformed args, wrong tool, request error, missing tool
    bad_resps = iter(
        [
            {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "hass_light_control",
                            "arguments": "{invalid",
                        }
                    }
                ],
                "ttft_s": 0.2,
                "wall_s": 0.3,
            },
            {
                "ok": True,
                "content": "",
                "tool_calls": [{"function": {"name": "wrong_tool", "arguments": "{}"}}],
                "ttft_s": 0.2,
                "wall_s": 0.3,
            },
            {"ok": False, "error": "502", "wall_s": 0.1},
            {
                "ok": True,
                "content": "no tool called",
                "tool_calls": [],
                "ttft_s": 0.2,
                "wall_s": 0.3,
            },
            {
                "ok": True,
                "content": "Lyon",
                "tool_calls": [],
                "ttft_s": 0.2,
                "wall_s": 0.3,
            },
        ]
    )
    monkeypatch.setattr(ec, "post_chat_stream", lambda *a, **k: next(bad_resps))
    bad_out = ec.bench_hass("http://127.0.0.1:8087", "local-llm", ec.PROFILES["qwen"])
    assert bad_out["passed"] == 0

    # All-error case
    monkeypatch.setattr(
        ec,
        "post_chat_stream",
        lambda *a, **k: {"ok": False, "error": "down", "wall_s": 0.1},
    )
    err_out = ec.bench_hass(
        "http://127.0.0.1:8087", "local-llm", ec.PROFILES["nemochonk"]
    )
    assert err_out["mean_ttft_s"] is None
    assert err_out["p95_ttft_s"] is None
    assert err_out["mean_wall_s"] is None


def test_main_full_skip_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []
    seen_keys: list[str | None] = []

    seen_dt_kwargs: list[dict[str, Any]] = []
    monkeypatch.setattr(ec, "ensure_eval_fixtures", lambda path, **k: Path(path))
    monkeypatch.setattr(
        ec,
        "capture_deployment_tuple",
        lambda ep, m, *, api_key=None, engine_override=None, extra_meta=None: (
            seen_dt_kwargs.append(
                {"engine_override": engine_override, "extra_meta": extra_meta}
            )
            or {"engine": engine_override or "llama.cpp", "host": "x570"}
        ),
    )
    monkeypatch.setattr(
        ec,
        "bench_speed_and_slots",
        lambda ep, m, p, mp, ctx, *, api_key=None: (
            calls.append("speed")
            or seen_keys.append(api_key)
            or {
                "curves": [
                    {"target_ctx": 4096, "prefill_tok_s": 900.0, "decode_tok_s": 55.0},
                    {"target_ctx": 65536, "prefill_tok_s": 600.0, "decode_tok_s": 35.0},
                ],
                "prefix_cache": {},
                "concurrency": [],
            }
        ),
    )
    monkeypatch.setattr(
        ec,
        "bench_hermes_tools",
        lambda ep, m, p, *, api_key=None: (
            calls.append("hermes_tools") or {"passed": 5, "total": 5}
        ),
    )
    monkeypatch.setattr(
        ec,
        "bench_coding_tasks",
        lambda ep, m, p, *, api_key=None: (
            calls.append("coding") or {"passed": 4, "total": 4}
        ),
    )
    monkeypatch.setattr(
        ec,
        "bench_vision_ocr",
        lambda ep, m, p, fd, *, api_key=None: (
            calls.append("ocr") or {"cer_mean": 0.01, "mean_wall_s": 3.5}
        ),
    )
    monkeypatch.setattr(
        ec,
        "bench_long_context",
        lambda ep, m, p, fd, *, api_key=None: (
            calls.append("mrcr") or {"exact_hits": 3, "tasks_run": 3}
        ),
    )
    monkeypatch.setattr(
        ec,
        "bench_hass",
        lambda ep, m, p, *, api_key=None: (
            calls.append("hass") or {"passed": 5, "total": 5, "mean_ttft_s": 0.12}
        ),
    )

    out_file = tmp_path / "out" / "full.json"
    hist_dir = tmp_path / "history"
    rc = ec.main(
        [
            "--label",
            "cand-1",
            "--endpoint",
            "http://127.0.0.1:8087",
            "--model",
            "local-llm",
            "--profile",
            "glimmer",
            "--fixtures-dir",
            str(tmp_path / "fx"),
            "--api-key",
            "cli-secret",
            "--engine",
            "llamAmpere",
            "--extra-meta",
            '{"split_mode": "row", "tensor_parallel": 2, "gpu_count": 2}',
            "--save-to-history",
            str(hist_dir),
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    assert calls == ["speed", "hermes_tools", "coding", "ocr", "mrcr", "hass"]
    assert seen_keys == ["cli-secret"]
    assert seen_dt_kwargs == [
        {
            "engine_override": "llamAmpere",
            "extra_meta": {"split_mode": "row", "tensor_parallel": 2, "gpu_count": 2},
        }
    ]
    stdout_text = capsys.readouterr().out
    assert "DONE [cand-1]" in stdout_text
    assert "Saved history copy to" in stdout_text
    assert out_file.is_file()
    saved_full = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved_full["schema_version"] == "eval-candidate-v2"
    assert saved_full["deployment_tuple"] == {"engine": "llamAmpere", "host": "x570"}
    eval_copies = list((hist_dir / "evals").glob("cand-1_*.json"))
    assert len(eval_copies) == 1

    # Resume when all sections exist -> zero new benchmark calls
    calls.clear()
    rc_resume = ec.main(
        [
            "--label",
            "cand-1",
            "--endpoint",
            "http://127.0.0.1:8087",
            "--model",
            "local-llm",
            "--profile",
            "glimmer",
            "--fixtures-dir",
            str(tmp_path / "fx"),
            "--resume",
            "--output",
            str(out_file),
        ]
    )
    assert rc_resume == 0
    assert calls == []
    assert "DONE [cand-1]" in capsys.readouterr().out

    # Skip vision & mrcr + --resume on nonexistent file + OPENAI_API_KEY env fallback
    calls.clear()
    seen_keys.clear()
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    skip_file = tmp_path / "out" / "skip.json"
    rc_skip = ec.main(
        [
            "--label",
            "cand-2",
            "--endpoint",
            "http://127.0.0.1:8087",
            "--model",
            "local-llm",
            "--profile",
            "nemochonk",
            "--fixtures-dir",
            str(tmp_path / "fx"),
            "--skip-vision",
            "--skip-mrcr",
            "--resume",
            "--output",
            str(skip_file),
        ]
    )
    assert rc_skip == 0
    assert calls == ["speed", "hermes_tools", "coding", "hass"]
    assert seen_keys == ["env-key"]
    saved = json.loads(skip_file.read_text(encoding="utf-8"))
    assert "ocr" not in saved
    assert "mrcr" not in saved


def test_capture_deployment_tuple_and_save_to_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    direct_evals = tmp_path / "evals"
    saved_direct = ec.save_to_history(
        {"label": "!!!", "timestamp": "2026-12-22T00:00:00Z"}, direct_evals
    )
    assert saved_direct.parent == direct_evals
    assert saved_direct.name.startswith("eval_")

    monkeypatch.setattr(
        ec.deployment_tuple,
        "detect_engine_from_endpoint",
        lambda ep, m, engine_override=None, api_key=None, extra_meta=None: (
            ec.deployment_tuple.DeploymentTuple(
                engine=engine_override or "basalt",
                host="gx10",
                model_alias=m,
                extra_meta=extra_meta or {},
            )
        ),
    )
    dt_dict = ec.capture_deployment_tuple(
        "https://gx10-llm.vendeuvre.lan",
        "gx10-llm",
        engine_override="glimmer-turbo",
        extra_meta={"gpu_count": 2},
    )
    assert dt_dict["engine"] == "glimmer-turbo"
    assert dt_dict["host"] == "gx10"
    assert dt_dict["extra_meta"] == {"gpu_count": 2}
