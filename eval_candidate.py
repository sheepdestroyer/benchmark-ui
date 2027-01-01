#!/usr/bin/env python3
"""Unified 5-dimension evaluator for local LLM stack candidates.

Dimensions:
  1. Speed, prefix cache, and multi-slot parallel scaling (C=1,2,4[,8])
  2. Agentic tool-calling & coding (Hermes tool-call suite + 4 executable Python coding tasks)
  3. DIVORCE-IA Vision/OCR (6-page FR/JA gold suite using ``bench_ocr.score_ocr_page``)
  4. Long-context multi-needle recall (MRCR at 32K, 100K, 180K using ``bench_mrcr.score_mrcr_task``)
  5. Home Assistant Assist latency & function-calling accuracy (5 commands, fast mode)
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import median
from typing import Any

import bench_mrcr
import bench_ocr
import build_eval_fixtures
import deployment_tuple
from utils import validate_endpoint_url

EVAL_CANDIDATE_SCHEMA_VERSION = "eval-candidate-v2"
DEFAULT_FIXTURES_DIR = build_eval_fixtures.DEFAULT_OUTPUT_DIR

# Model-family official/Unsloth sampling profiles (AGENTS.md L1)
# Note: glimmer/nemochonk use reasoning_effort="low" in fast mode because stock llama.cpp
# falls back to xhigh when given "none", and Basalt maps "none" to "low".
PROFILES: dict[str, dict[str, Any]] = {
    "qwen": {
        "think": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.0,
        },
        "fast": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "ocr": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
    },
    "glimmer": {
        "think": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "reasoning_effort": "high",
        },
        "fast": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "reasoning_effort": "low",
        },
        "ocr": {
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "reasoning_effort": "low",
        },
    },
    "nemochonk": {
        "think": {
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "top_k": 0,
            "reasoning_effort": "high",
        },
        "fast": {
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "top_k": 0,
            "reasoning_effort": "low",
        },
        "ocr": {
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "top_k": 0,
            "reasoning_effort": "low",
        },
    },
}


def ensure_eval_fixtures(
    fixtures_dir: Path | str,
    *,
    need_ocr: bool = True,
    need_mrcr: bool = True,
) -> Path:
    """Ensure required OCR/MRCR fixtures exist under ``fixtures_dir``, auto-building if missing."""
    base = Path(fixtures_dir)
    if need_ocr:
        ocr_dir = base / "ocr_gold"
        if not (
            (ocr_dir / "gold.json").is_file() and (ocr_dir / "manifest.json").is_file()
        ):
            build_eval_fixtures.build_ocr_gold(ocr_dir)
    if need_mrcr:
        mrcr_path = base / "mrcr_tasks.json"
        if not mrcr_path.is_file():
            build_eval_fixtures.build_mrcr_tasks(mrcr_path)
    return base


def post_chat_stream(
    endpoint: str,
    payload: dict[str, Any],
    *,
    timeout: float = 300.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Streaming chat completion with accurate TTFT, content, reasoning, tool_calls, and usage."""
    body = dict(payload)
    body["stream"] = True
    body.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=data,
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_map: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None
    chunks_seen = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if chunk_str == "[DONE]":
                    break
                try:
                    ev = json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                tc = delta.get("tool_calls")
                if (c or r or tc) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content_parts.append(c)
                    chunks_seen += 1
                if r:
                    reasoning_parts.append(r)
                    chunks_seen += 1
                if isinstance(tc, list):
                    for item in tc:
                        idx = int(item.get("index", 0))
                        slot = tool_calls_map.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if item.get("id"):
                            slot["id"] = item["id"]
                        fn = item.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
                        chunks_seen += 1
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:400]
        return {
            "ok": False,
            "error": f"HTTP {exc.code}: {err_body}",
            "wall_s": round(time.perf_counter() - t0, 4),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": round(time.perf_counter() - t0, 4),
        }

    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or chunks_seen)
    reasoning_tok = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    )
    cached_tok = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    )
    decode_s = max(wall - ttft, 1e-4)
    prefill_tps = float(
        timings.get("prompt_per_second")
        or (prompt_tok / max(ttft, 1e-4) if prompt_tok else 0.0)
    )
    decode_tps = float(
        timings.get("predicted_per_second")
        or (max(comp_tok - 1, 1) / decode_s if comp_tok > 1 else 0.0)
    )

    tool_calls = [tool_calls_map[k] for k in sorted(tool_calls_map)]
    return {
        "ok": True,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft, 4),
        "wall_s": round(wall, 4),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "reasoning_tokens": reasoning_tok,
        "cached_tokens": cached_tok,
        "prefill_tok_s": round(prefill_tps, 1),
        "decode_tok_s": round(decode_tps, 1),
        "timings": timings,
    }


def make_filler_prompt(target_tokens: int, salt: str) -> str:
    """Build a synthetic telemetry prompt targeting ``target_tokens`` tokens."""
    unit = (
        f"[{salt}] Distributed homelab telemetry packet verified checksum OK; "
        "storage latency nominal; replication lag zero milliseconds; node state healthy. "
    )
    repeats = max(1, (target_tokens * 4) // len(unit))
    return (
        unit * repeats
    ) + "\n\nSummarize the single overall system state in exactly 90 concise words."


def bench_speed_and_slots(
    endpoint: str,
    model: str,
    profile: dict[str, Any],
    max_parallel: int,
    contexts: list[int],
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Measure prefill/decode curves, prefix-cache speedup, and parallel slot scaling."""
    fast_params = dict(profile["fast"])
    post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
            **fast_params,
        },
        timeout=120.0,
        api_key=api_key,
    )

    curves = []
    for ctx in contexts:
        prompt = make_filler_prompt(ctx, f"ctx{ctx}-{int(time.time())}")
        r = post_chat_stream(
            endpoint,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 128,
                **fast_params,
            },
            timeout=240.0,
            api_key=api_key,
        )
        curves.append(
            {
                "target_ctx": ctx,
                "ok": r["ok"],
                "error": r.get("error"),
                "prompt_tokens": r.get("prompt_tokens", 0),
                "completion_tokens": r.get("completion_tokens", 0),
                "ttft_s": r.get("ttft_s"),
                "wall_s": r.get("wall_s"),
                "prefill_tok_s": r.get("prefill_tok_s"),
                "decode_tok_s": r.get("decode_tok_s"),
            }
        )

    shared = make_filler_prompt(8000, f"prefix-{int(time.time())}")
    r_cold = post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": shared + "\nAnswer A: give 1 sentence."}
            ],
            "max_tokens": 48,
            **fast_params,
        },
        timeout=180.0,
        api_key=api_key,
    )
    r_warm = post_chat_stream(
        endpoint,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": shared + "\nAnswer B: give 1 sentence."}
            ],
            "max_tokens": 48,
            **fast_params,
        },
        timeout=180.0,
        api_key=api_key,
    )
    speedup = (
        round(r_cold["ttft_s"] / max(r_warm["ttft_s"], 1e-4), 2)
        if r_cold["ok"] and r_warm["ok"]
        else None
    )

    slot_levels = [c for c in (1, 2, 4, 8) if c <= max_parallel]
    concurrency = []
    for c in slot_levels:
        prompts = [
            make_filler_prompt(4000, f"conc-{c}-{i}-{int(time.time())}")
            for i in range(c)
        ]
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(
                    post_chat_stream,
                    endpoint,
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": p}],
                        "max_tokens": 128,
                        **fast_params,
                    },
                    timeout=240.0,
                    api_key=api_key,
                )
                for p in prompts
            ]
            results = [f.result() for f in futs]
        wall = time.perf_counter() - t_start
        ok_res = [x for x in results if x["ok"]]
        total_comp = sum(x["completion_tokens"] for x in ok_res)
        mean_ttft = (
            round(sum(x["ttft_s"] for x in ok_res) / len(ok_res), 3) if ok_res else None
        )
        per_slot_tps = (
            round(sum(x["decode_tok_s"] for x in ok_res) / len(ok_res), 1)
            if ok_res
            else 0.0
        )
        agg_tps = round(total_comp / max(wall, 1e-4), 1)
        concurrency.append(
            {
                "concurrency": c,
                "ok": len(ok_res),
                "errors": c - len(ok_res),
                "wall_s": round(wall, 3),
                "mean_ttft_s": mean_ttft,
                "per_slot_decode_tok_s": per_slot_tps,
                "aggregate_tok_s": agg_tps,
            }
        )

    return {
        "curves": curves,
        "prefix_cache": {
            "cold_ttft_s": r_cold.get("ttft_s"),
            "warm_ttft_s": r_warm.get("ttft_s"),
            "speedup": speedup,
            "prompt_tokens": r_cold.get("prompt_tokens"),
            "warm_cached_tokens": r_warm.get("cached_tokens"),
        },
        "concurrency": concurrency,
    }


def bench_hermes_tools(
    endpoint: str,
    model: str,
    profile: dict[str, Any],
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """5 realistic Hermes agent tool-calling tests with official thinking parameters."""
    think_params = dict(profile["think"])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_logs",
                "description": "Query VictoriaLogs for host logs in a time window.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "host": {"type": "string"},
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["host", "query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk by absolute path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_command",
                "description": "Execute a read-only diagnostic shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]

    cases = [
        (
            "single_tool",
            [
                {
                    "role": "user",
                    "content": "Check VictoriaLogs on host 'vps' for query 'status:502' with limit 20.",
                }
            ],
            lambda tcs, txt: (
                len(tcs) == 1
                and tcs[0]["function"]["name"] == "query_logs"
                and json.loads(tcs[0]["function"]["arguments"]).get("host") == "vps"
            ),
        ),
        (
            "parallel_two_tools",
            [
                {
                    "role": "user",
                    "content": (
                        "In a single turn, call read_file on '/etc/hostname' "
                        "AND call query_logs on host 'x570' with query 'level:error'."
                    ),
                }
            ],
            lambda tcs, txt: (
                len(tcs) >= 2
                and {"read_file", "query_logs"}.issubset(
                    {tc["function"]["name"] for tc in tcs}
                )
            ),
        ),
        (
            "tool_result_synthesis",
            [
                {"role": "user", "content": "Check why HAProxy returned 503 on x570."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "query_logs",
                                "arguments": '{"host":"x570","query":"503"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": '{"hits": 3, "sample": "backend x570-llm-backend has no server available (503 SC--)"}',
                },
            ],
            lambda tcs, txt: (
                len(tcs) == 0 and "x570-llm-backend" in txt and "503" in txt
            ),
        ),
        (
            "error_recovery_retry",
            [
                {
                    "role": "user",
                    "content": "Read /etc/homelab/SERVICES.md starting at line 1.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"/wrong/SERVICES.md"}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": "ERROR: FileNotFoundError: /wrong/SERVICES.md",
                },
            ],
            lambda tcs, txt: (
                len(tcs) >= 1
                and tcs[0]["function"]["name"] == "read_file"
                and json.loads(tcs[0]["function"]["arguments"]).get("path")
                == "/etc/homelab/SERVICES.md"
            ),
        ),
        (
            "no_tool_refusal",
            [
                {
                    "role": "user",
                    "content": "Do not call any tools. Explain in one sentence what HTTP 502 Bad Gateway means.",
                }
            ],
            lambda tcs, txt: len(tcs) == 0 and len(txt.strip()) > 15,
        ),
    ]

    passed = 0
    malformed = 0
    raw_leaks = 0
    total_wall = 0.0
    total_comp = 0
    total_reason = 0
    details = []
    leak_re = re.compile(r"<tool_call>|<\|tool_call|<function=|\[TOOL_CALLS\]")

    for name, messages, check_fn in cases:
        r = post_chat_stream(
            endpoint,
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "max_tokens": 2048,
                **think_params,
            },
            timeout=180.0,
            api_key=api_key,
        )
        ok_case = False
        bad_json = 0
        if r["ok"]:
            total_wall += r["wall_s"]
            total_comp += r["completion_tokens"]
            total_reason += r["reasoning_tokens"]
            if leak_re.search(r["content"]):
                raw_leaks += 1
            for tc in r["tool_calls"]:
                try:
                    json.loads(tc["function"]["arguments"])
                except Exception:
                    bad_json += 1
            malformed += bad_json
            if bad_json == 0:
                try:
                    ok_case = bool(check_fn(r["tool_calls"], r["content"]))
                except Exception:
                    ok_case = False
        if ok_case:
            passed += 1
        details.append(
            {
                "name": name,
                "passed": ok_case,
                "tool_calls": len(r.get("tool_calls") or []),
                "malformed": bad_json,
                "wall_s": r.get("wall_s"),
                "comp_tok": r.get("completion_tokens"),
                "reason_tok": r.get("reasoning_tokens"),
                "error": r.get("error"),
            }
        )

    return {
        "passed": passed,
        "total": len(cases),
        "malformed": malformed,
        "raw_leaks": raw_leaks,
        "total_wall_s": round(total_wall, 2),
        "total_comp_tokens": total_comp,
        "total_reasoning_tokens": total_reason,
        "details": details,
    }


def bench_coding_tasks(
    endpoint: str,
    model: str,
    profile: dict[str, Any],
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """4 self-contained Python coding tasks verified via pytest in ephemeral temp dirs."""
    think_params = dict(profile["think"])
    tasks = [
        (
            "convex_hull_pareto",
            "Write a Python module with function `upper_pareto_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]` "
            "where each tuple is `(cost, score)`. Return the upper convex hull of non-dominated points (strictly increasing score as cost increases, "
            "no point strictly below the chord between two selected points), sorted by ascending cost. Handle duplicates at same cost (keep max score) and empty/single inputs. "
            "Return ONLY a single ```python ... ``` code block.",
            "from sol import upper_pareto_hull\n"
            "def test_hull():\n"
            "    pts = [(73.64, 37), (608.88, 38), (932.54, 47), (1014.39, 54), (4271.67, 55), (6134.97, 61)]\n"
            "    res = upper_pareto_hull(pts)\n"
            "    assert res == [(73.64, 37), (1014.39, 54), (6134.97, 61)]\n"
            "def test_edges():\n"
            "    assert upper_pareto_hull([]) == []\n"
            "    assert upper_pareto_hull([(5, 10), (5, 20), (10, 15)]) == [(5, 20)]\n",
        ),
        (
            "token_bucket_limiter",
            "Write a Python module with class `TokenBucket(rate: float, capacity: float, clock=time.monotonic)` supporting "
            "`allow(tokens: float = 1.0) -> bool` and `wait_time(tokens: float = 1.0) -> float` (seconds until `tokens` would be available, 0.0 if available now; raise ValueError if tokens > capacity or tokens < 0). "
            "Starts full (`capacity`). Return ONLY a single ```python ... ``` code block.",
            "import pytest\nfrom sol import TokenBucket\n"
            "def test_bucket():\n"
            "    t = [0.0]\n"
            "    b = TokenBucket(rate=2.0, capacity=4.0, clock=lambda: t[0])\n"
            "    assert b.allow(3.0) is True\n"
            "    assert b.allow(2.0) is False\n"
            "    assert abs(b.wait_time(2.0) - 0.5) < 1e-6\n"
            "    t[0] += 0.5\n"
            "    assert b.allow(2.0) is True\n"
            "    t[0] += 100.0\n"
            "    assert b.allow(4.0) is True\n"
            "    with pytest.raises(ValueError): b.allow(5.0)\n",
        ),
        (
            "semver_range_match",
            "Write a Python module with `satisfies(version: str, expr: str) -> bool` supporting space-separated comparators "
            "(`>=`, `<=`, `>`, `<`, `==`, `!=`, `^`, `~`) and `||` OR groups on `MAJOR.MINOR.PATCH` versions. "
            "Caret `^1.2.3` means `>=1.2.3 <2.0.0`, `^0.2.3` means `>=0.2.3 <0.3.0`, `^0.0.3` means `>=0.0.3 <0.0.4`. "
            "Tilde `~1.2.3` means `>=1.2.3 <1.3.0`. Return ONLY a single ```python ... ``` code block.",
            "from sol import satisfies\n"
            "def test_semver():\n"
            "    assert satisfies('1.5.0', '^1.2.3')\n"
            "    assert not satisfies('2.0.0', '^1.2.3')\n"
            "    assert satisfies('0.2.9', '^0.2.3')\n"
            "    assert not satisfies('0.3.0', '^0.2.3')\n"
            "    assert satisfies('0.0.3', '^0.0.3') and not satisfies('0.0.4', '^0.0.3')\n"
            "    assert satisfies('1.2.9', '~1.2.3') and not satisfies('1.3.0', '~1.2.3')\n"
            "    assert satisfies('2.1.0', '>=1.0.0 <1.5.0 || >=2.0.0 !=2.0.5')\n"
            "    assert not satisfies('2.0.5', '>=2.0.0 !=2.0.5')\n",
        ),
        (
            "dag_toposort_layers",
            "Write a Python module with `parallel_layers(deps: dict[str, list[str]]) -> list[list[str]]` where `deps[node]` "
            "lists prerequisites of `node` (note: a prerequisite may not appear as a top-level key and must still be included). "
            "Return lexicographically sorted layers of nodes that can execute in parallel (earliest possible layer per node). "
            "Raise `ValueError` on any cycle. Return ONLY a single ```python ... ``` code block.",
            "import pytest\nfrom sol import parallel_layers\n"
            "def test_layers():\n"
            "    assert parallel_layers({'c': ['a', 'b'], 'b': ['a'], 'd': ['b']}) == [['a'], ['b'], ['c', 'd']]\n"
            "    assert parallel_layers({'x': []}) == [['x']]\n"
            "    with pytest.raises(ValueError): parallel_layers({'a': ['b'], 'b': ['a']})\n",
        ),
    ]

    passed = 0
    total_wall = 0.0
    total_comp = 0
    details = []
    code_re = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)

    for name, prompt, test_code in tasks:
        r = post_chat_stream(
            endpoint,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8192,
                **think_params,
            },
            timeout=240.0,
            api_key=api_key,
        )
        ok_task = False
        err_msg = r.get("error")
        if r["ok"]:
            total_wall += r["wall_s"]
            total_comp += r["completion_tokens"]
            m = code_re.search(r["content"])
            code = m.group(1) if m else r["content"]
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "sol.py").write_text(code, encoding="utf-8")
                (Path(td) / "test_sol.py").write_text(test_code, encoding="utf-8")
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "-q",
                        "-o",
                        "addopts=",
                        "test_sol.py",
                    ],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                ok_task = proc.returncode == 0
                if not ok_task:
                    err_msg = (proc.stdout + proc.stderr).strip()[-250:]
        if ok_task:
            passed += 1
        details.append(
            {
                "name": name,
                "passed": ok_task,
                "wall_s": r.get("wall_s"),
                "comp_tok": r.get("completion_tokens"),
                "reason_tok": r.get("reasoning_tokens"),
                "error": err_msg,
            }
        )

    return {
        "passed": passed,
        "total": len(tasks),
        "total_wall_s": round(total_wall, 2),
        "total_comp_tokens": total_comp,
        "details": details,
    }


def bench_vision_ocr(
    endpoint: str,
    model: str,
    profile: dict[str, Any],
    fixtures_dir: Path | str,
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run DIVORCE-IA CanonicalPageVision OCR on 6-page gold suite with official sampling."""
    ocr_params = dict(profile["ocr"])
    cases = bench_ocr.load_ocr_gold_cases(
        Path(fixtures_dir) / "ocr_gold", profile="full"
    )
    per_page = []
    cers: list[float] = []
    wers: list[float] = []
    times: list[float] = []
    invalid_json = 0
    runaways = 0
    errors = 0

    for c in cases:
        b64 = base64.b64encode(c["png_bytes"]).decode("ascii")
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": bench_ocr.CANONICAL_OCR_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
            "max_tokens": 4096,
            **ocr_params,
        }
        r = post_chat_stream(endpoint, payload, timeout=240.0, api_key=api_key)
        if not r["ok"]:
            errors += 1
            per_page.append(
                {
                    "page_id": c["page_id"],
                    "stratum": c["stratum"],
                    "error": r.get("error"),
                }
            )
            continue
        times.append(r["wall_s"])
        raw = r["content"].strip()
        fm = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
        json_str = fm.group(1) if fm else raw
        try:
            obj = json.loads(json_str)
            hyp_text = str(obj.get("text") or "")
            valid_j = True
        except Exception:
            valid_j = False
            invalid_json += 1
            hyp_text = raw
        scored = bench_ocr.score_ocr_page(c["text"], hyp_text)
        if scored["runaway"]:
            runaways += 1
        cers.append(scored["cer"])
        wers.append(scored["wer"])
        per_page.append(
            {
                "page_id": c["page_id"],
                "stratum": c["stratum"],
                "valid_json": valid_j,
                "cer": scored["cer"],
                "wer": scored["wer"],
                "runaway": scored["runaway"],
                "wall_s": r["wall_s"],
                "comp_tok": r["completion_tokens"],
            }
        )

    return {
        "pages_run": len(cases),
        "pages_scored": len(cers),
        "errors": errors,
        "invalid_json": invalid_json,
        "runaways": runaways,
        "cer_mean": round(sum(cers) / len(cers), 4) if cers else None,
        "cer_median": round(median(cers), 4) if cers else None,
        "wer_mean": round(sum(wers) / len(wers), 4) if wers else None,
        "mean_wall_s": round(sum(times) / len(times), 2) if times else None,
        "per_page": per_page,
    }


def bench_long_context(
    endpoint: str,
    model: str,
    profile: dict[str, Any],
    fixtures_dir: Path | str,
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run 3 multi-needle MRCR recall tasks (32K, 100K, 180K)."""
    fast_params = dict(profile["fast"])
    tasks = json.loads(
        (Path(fixtures_dir) / "mrcr_tasks.json").read_text(encoding="utf-8")
    )
    per_task = []
    ratios: list[float] = []
    errors = 0

    for t in tasks:
        r = post_chat_stream(
            endpoint,
            {
                "model": model,
                "messages": t["messages"],
                "max_tokens": int(t.get("max_tokens") or 256),
                **fast_params,
            },
            timeout=300.0,
            api_key=api_key,
        )
        if not r["ok"]:
            errors += 1
            per_task.append(
                {"id": t["id"], "error": r.get("error"), "wall_s": r.get("wall_s")}
            )
            continue
        ans = t["target"]["answer"]
        txt = r["content"].strip()
        exact = ans in txt
        fake_resp = {"choices": [{"message": {"content": txt}}]}
        scored = bench_mrcr.score_mrcr_task(t, fake_resp)
        ratio = 1.0 if exact else scored["ratio"]
        ratios.append(ratio)
        per_task.append(
            {
                "id": t["id"],
                "prompt_tokens": r["prompt_tokens"],
                "exact": exact,
                "ratio": round(ratio, 4),
                "ttft_s": r["ttft_s"],
                "wall_s": r["wall_s"],
                "prefill_tok_s": r["prefill_tok_s"],
            }
        )

    return {
        "tasks_run": len(tasks),
        "errors": errors,
        "exact_hits": sum(1 for x in per_task if x.get("exact")),
        "mrcr_mean": round(sum(ratios) / len(ratios), 4) if ratios else None,
        "per_task": per_task,
    }


def bench_hass(
    endpoint: str,
    model: str,
    profile: dict[str, Any],
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """5 Home Assistant Assist commands (fast mode) testing TTFT + function-call accuracy."""
    fast_params = dict(profile["fast"])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "hass_light_control",
                "description": "Control smart lights in a room.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": {
                            "type": "string",
                            "enum": ["salon", "cuisine", "chambre", "bureau"],
                        },
                        "action": {
                            "type": "string",
                            "enum": ["turn_on", "turn_off", "set_brightness"],
                        },
                        "brightness_pct": {"type": "integer"},
                    },
                    "required": ["area", "action"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "hass_climate_set",
                "description": "Set target thermostat temperature in Celsius.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": {"type": "string"},
                        "temperature_c": {"type": "number"},
                    },
                    "required": ["area", "temperature_c"],
                },
            },
        },
    ]
    sys_msg = "Tu es l'assistant domotique Home Assistant. Réponds brièvement en français et appelle l'outil adapté."
    cases: list[tuple[str, str, str | None, dict[str, Any]]] = [
        (
            "fr_light_off",
            "Éteins la lumière de la cuisine.",
            "hass_light_control",
            {"area": "cuisine", "action": "turn_off"},
        ),
        (
            "fr_light_dim",
            "Mets la lumière du salon à 35 pour cent.",
            "hass_light_control",
            {"area": "salon", "brightness_pct": 35},
        ),
        (
            "fr_climate",
            "Règle le chauffage du bureau à 20.5 degrés.",
            "hass_climate_set",
            {"area": "bureau", "temperature_c": 20.5},
        ),
        (
            "en_light_on",
            "Turn on the bedroom (chambre) light.",
            "hass_light_control",
            {"area": "chambre", "action": "turn_on"},
        ),
        (
            "no_tool_chat",
            "Quelle est la capitale de la France ? Ne appelle aucun outil.",
            None,
            {},
        ),
    ]

    passed = 0
    ttfts: list[float] = []
    walls: list[float] = []
    details = []
    for name, prompt, exp_tool, exp_args in cases:
        r = post_chat_stream(
            endpoint,
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": prompt},
                ],
                "tools": tools,
                "max_tokens": 192,
                **fast_params,
            },
            timeout=60.0,
            api_key=api_key,
        )
        ok_c = False
        if r["ok"]:
            ttfts.append(r["ttft_s"])
            walls.append(r["wall_s"])
            tcs = r["tool_calls"]
            if exp_tool is None:
                ok_c = len(tcs) == 0 and "paris" in r["content"].lower()
            elif tcs and tcs[0]["function"]["name"] == exp_tool:
                try:
                    got = json.loads(tcs[0]["function"]["arguments"])
                    ok_c = all(
                        (
                            abs(float(got.get(k, -999)) - float(v)) < 0.01
                            if isinstance(v, (int, float))
                            else str(got.get(k, "")).lower() == str(v).lower()
                        )
                        for k, v in exp_args.items()
                    )
                except Exception:
                    ok_c = False
        if ok_c:
            passed += 1
        details.append(
            {
                "name": name,
                "passed": ok_c,
                "ttft_s": r.get("ttft_s"),
                "wall_s": r.get("wall_s"),
                "error": r.get("error"),
            }
        )

    return {
        "passed": passed,
        "total": len(cases),
        "mean_ttft_s": round(sum(ttfts) / len(ttfts), 3) if ttfts else None,
        "p95_ttft_s": round(sorted(ttfts)[-1], 3) if ttfts else None,
        "mean_wall_s": round(sum(walls) / len(walls), 3) if walls else None,
        "details": details,
    }


def capture_deployment_tuple(
    endpoint: str,
    model: str,
    *,
    api_key: str | None = None,
    engine_override: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Probe the target endpoint and serialize its DeploymentTuple provenance."""
    dt = deployment_tuple.detect_engine_from_endpoint(
        endpoint,
        model,
        engine_override=engine_override,
        api_key=api_key,
        extra_meta=extra_meta,
    )
    return deployment_tuple.deployment_tuple_to_dict(dt)


def save_to_history(payload: dict[str, Any], history_dir: Path | str) -> Path:
    """Atomically save a copy of an evaluation payload under ``<history_dir>/evals/``."""
    base = Path(history_dir)
    dest_dir = base if base.name == "evals" else base / "evals"
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_label = str(payload.get("label") or "eval")
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_label).strip("_") or "eval"
    ts = str(
        payload.get("timestamp") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )
    ts_slug = re.sub(r"[^0-9A-Za-z]+", "-", ts).strip("-")
    dest = dest_dir / f"{slug}_{ts_slug}.json"
    tmp_path = dest_dir / f".{dest.name}.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, dest)
    return dest


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the 5-dimension local LLM candidate evaluator."""
    ap = argparse.ArgumentParser(
        description="Run the 5-dimension local LLM candidate evaluation suite."
    )
    ap.add_argument("--label", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--fixtures-dir", default=str(DEFAULT_FIXTURES_DIR))
    ap.add_argument("--max-parallel", type=int, default=4)
    ap.add_argument("--contexts", default="4096,16384,65536")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-mrcr", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output", required=True)
    ap.add_argument("--save-to-history", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument(
        "--engine",
        default=None,
        help="Explicit inference engine override (e.g. llama.cpp, glimmer-turbo, llamAmpere, basalt)",
    )
    ap.add_argument(
        "--extra-meta",
        default=None,
        help="JSON object string or @path.json merged into deployment_tuple metadata",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    endpoint = validate_endpoint_url(args.endpoint, allow_private=True)
    api_key = (
        args.api_key or os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY")
    )
    parsed_extra_meta = deployment_tuple.parse_extra_meta(args.extra_meta)
    prof = PROFILES[args.profile]
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    fixtures_dir = ensure_eval_fixtures(
        args.fixtures_dir,
        need_ocr=not args.skip_vision,
        need_mrcr=not args.skip_mrcr,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
        out.setdefault("schema_version", EVAL_CANDIDATE_SCHEMA_VERSION)
    else:
        out = {
            "schema_version": EVAL_CANDIDATE_SCHEMA_VERSION,
            "label": args.label,
            "endpoint": endpoint,
            "model": args.model,
            "profile": args.profile,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    if "deployment_tuple" not in out:
        out["deployment_tuple"] = capture_deployment_tuple(
            endpoint,
            args.model,
            api_key=api_key,
            engine_override=args.engine,
            extra_meta=parsed_extra_meta,
        )

    def _save() -> None:
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    if "speed" not in out:
        print(
            f"[{args.label}] 1/5 Speed & parallel slots (max_parallel={args.max_parallel})...",
            flush=True,
        )
        out["speed"] = bench_speed_and_slots(
            endpoint, args.model, prof, args.max_parallel, contexts, api_key=api_key
        )
        _save()
    if "hermes_tools" not in out:
        print(f"[{args.label}] 2/5 Hermes tool calling...", flush=True)
        out["hermes_tools"] = bench_hermes_tools(
            endpoint, args.model, prof, api_key=api_key
        )
        _save()
    if "coding" not in out:
        print(f"[{args.label}] 2b/5 Coding tasks (4 pytest suites)...", flush=True)
        out["coding"] = bench_coding_tasks(endpoint, args.model, prof, api_key=api_key)
        _save()
    if not args.skip_vision and "ocr" not in out:
        print(f"[{args.label}] 3/5 DIVORCE-IA Vision OCR (6 gold pages)...", flush=True)
        out["ocr"] = bench_vision_ocr(
            endpoint, args.model, prof, fixtures_dir, api_key=api_key
        )
        _save()
    if not args.skip_mrcr and "mrcr" not in out:
        print(
            f"[{args.label}] 4/5 Long-Context MRCR (32K/100K/180K)...",
            flush=True,
        )
        out["mrcr"] = bench_long_context(
            endpoint, args.model, prof, fixtures_dir, api_key=api_key
        )
        _save()
    if "hass" not in out:
        print(f"[{args.label}] 5/5 Home Assistant Assist (5 commands)...", flush=True)
        out["hass"] = bench_hass(endpoint, args.model, prof, api_key=api_key)
        _save()

    if args.save_to_history:
        saved = save_to_history(out, args.save_to_history)
        print(f"Saved history copy to {saved}", flush=True)

    c4k: dict[str, Any] = next(
        (c for c in out["speed"]["curves"] if c["target_ctx"] == 4096), {}
    )
    c64k: dict[str, Any] = next(
        (c for c in out["speed"]["curves"] if c["target_ctx"] == 65536), {}
    )
    print(
        f"DONE [{args.label}]: 4K={c4k.get('prefill_tok_s')}/{c4k.get('decode_tok_s')} tok/s | "
        f"64K={c64k.get('prefill_tok_s')}/{c64k.get('decode_tok_s')} tok/s | "
        f"Tools={out['hermes_tools']['passed']}/{out['hermes_tools']['total']} | "
        f"Code={out['coding']['passed']}/{out['coding']['total']} | "
        f"OCR_CER={out.get('ocr', {}).get('cer_mean')} ({out.get('ocr', {}).get('mean_wall_s')}s) | "
        f"MRCR={out.get('mrcr', {}).get('exact_hits')}/{out.get('mrcr', {}).get('tasks_run')} | "
        f"HASS={out['hass']['passed']}/{out['hass']['total']} ({out['hass']['mean_ttft_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
