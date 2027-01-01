"""Unit tests for spillover_bench.py (100% statement and branch coverage)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

import spillover_bench as sb


class _FakeStreamResponse:
    def __init__(
        self,
        lines: list[str],
        *,
        headers: dict[str, str] | None = None,
        status_exc: Exception | None = None,
    ) -> None:
        self._lines = lines
        self.headers = headers or {}
        self._status_exc = status_exc

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def raise_for_status(self) -> None:
        if self._status_exc is not None:
            raise self._status_exc

    def iter_lines(self, decode_unicode: bool = True) -> list[str]:
        return self._lines


def test_parse_int_list_and_percentile() -> None:
    assert sb.parse_int_list("1, 2,4,8", name="thresholds") == [1, 2, 4, 8]
    with pytest.raises(ValueError, match="at least one"):
        sb.parse_int_list(" , ", name="thresholds")
    with pytest.raises(ValueError, match="Invalid integer"):
        sb.parse_int_list("1,abc", name="thresholds")
    with pytest.raises(ValueError, match="must be > 0"):
        sb.parse_int_list("1,0", name="thresholds")

    assert sb.percentile([], 50.0) is None
    assert sb.percentile([0.1, 0.2, 0.3, 0.4, 0.5], 50.0) == 0.3
    assert sb.percentile([0.1, 0.2, 0.3, 0.4, 0.5], 95.0) == 0.5


def test_detect_served_host() -> None:
    assert sb.detect_served_host({"X-Local-Pool-Host": "x570-llm"}, None) == "x570"
    # Authoritative x-local-pool-host must override model substring hints
    assert (
        sb.detect_served_host({"X-Local-Pool-Host": "gx10"}, "Muse-Glimmer-1.5")
        == "gx10"
    )
    # Arbitrary host/engine/model labels supported cleanly
    assert (
        sb.detect_served_host({"X-Local-Pool-Host": "gpu-node-3"}, "local-llm")
        == "gpu-node-3"
    )
    assert sb.detect_served_host({}, "Muse-Glimmer-1.5") == "x570"
    assert sb.detect_served_host({}, "openai/llamAmpere-30b") == "x570"
    assert sb.detect_served_host({"X-Served-By": "gx10"}, None) == "gx10"
    assert sb.detect_served_host({}, "Mistral-5-Nano") == "gx10"
    assert (
        sb.detect_served_host({"X-Upstream-Host": ""}, "openai/qwen3.9-coder")
        == "qwen3.9-coder"
    )
    assert sb.detect_served_host({}, "local-llm") == "unknown"
    assert sb.detect_served_host({}, None) == "unknown"


def test_stream_spillover_request_all_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = [
        "",
        ": keepalive",
        "data: {not json",
        'data: {"model": "x570-llm", "choices": []}',
        'data: {"choices": [{"delta": {"role": "assistant"}}]}',
        'data: {"choices": [{"delta": {"reasoning": "think"}}]}',
        'data: {"choices": [{"delta": {"content": "ok"}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 800}}}',
        "data: [DONE]",
    ]
    captured_headers: list[dict[str, str]] = []

    def fake_post(*a: Any, **k: Any) -> _FakeStreamResponse:
        captured_headers.append(dict(k.get("headers") or {}))
        return _FakeStreamResponse(lines, headers={"X-Local-Pool-Host": "x570"})

    monkeypatch.setattr(sb.requests, "post", fake_post)
    ok = sb.stream_spillover_request(
        "http://127.0.0.1:5000",
        {"model": "local-llm", "messages": []},
        api_key="k",
        session_id="spill-sess-0",
    )
    assert ok["ok"] is True
    assert captured_headers[0]["x-session-id"] == "spill-sess-0"
    assert ok["host"] == "x570"
    assert ok["prompt_tokens"] == 1000
    assert ok["cached_tokens"] == 800
    assert ok["completion_tokens"] == 50

    # Stream ending at EOF without DONE and without token deltas -> ttft == wall
    monkeypatch.setattr(
        sb.requests,
        "post",
        lambda *a, **k: _FakeStreamResponse([]),
    )
    empty = sb.stream_spillover_request(
        "http://127.0.0.1:5000", {"model": "local-llm", "messages": []}
    )
    assert empty["ok"] is True
    assert empty["ttft_s"] == empty["wall_s"]
    assert empty["host"] == "unknown"

    # Request failure path
    monkeypatch.setattr(
        sb.requests,
        "post",
        MagicMock(side_effect=requests.RequestException("connection refused")),
    )
    err = sb.stream_spillover_request(
        "http://127.0.0.1:5000", {"model": "local-llm", "messages": []}
    )
    assert err["ok"] is False
    assert "connection refused" in err["error"]


def test_admin_spillover_threshold_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {"primary_max_slots": 4}
    monkeypatch.setattr(sb.requests, "get", lambda *a, **k: ok_resp)
    assert sb.get_spillover_threshold("http://127.0.0.1:5000") == 4

    alt_resp = MagicMock(status_code=200)
    alt_resp.json.return_value = {"spillover_threshold": 2}
    monkeypatch.setattr(sb.requests, "get", lambda *a, **k: alt_resp)
    assert sb.get_spillover_threshold("http://127.0.0.1:5000") == 2

    bad_type = MagicMock(status_code=200)
    bad_type.json.return_value = [1, 2]
    monkeypatch.setattr(sb.requests, "get", lambda *a, **k: bad_type)
    assert sb.get_spillover_threshold("http://127.0.0.1:5000") is None

    bool_val = MagicMock(status_code=200)
    bool_val.json.return_value = {"primary_max_slots": True}
    monkeypatch.setattr(sb.requests, "get", lambda *a, **k: bool_val)
    assert sb.get_spillover_threshold("http://127.0.0.1:5000") is None

    not_found = MagicMock(status_code=404)
    monkeypatch.setattr(sb.requests, "get", lambda *a, **k: not_found)
    assert sb.get_spillover_threshold("http://127.0.0.1:5000") is None

    monkeypatch.setattr(
        sb.requests, "get", MagicMock(side_effect=requests.RequestException("down"))
    )
    assert sb.get_spillover_threshold("http://127.0.0.1:5000") is None

    monkeypatch.setattr(sb.requests, "post", lambda *a, **k: MagicMock(status_code=200))
    assert sb.set_spillover_threshold("http://127.0.0.1:5000", 2) is True

    monkeypatch.setattr(sb.requests, "post", lambda *a, **k: MagicMock(status_code=500))
    assert sb.set_spillover_threshold("http://127.0.0.1:5000", 2) is False

    monkeypatch.setattr(
        sb.requests, "post", MagicMock(side_effect=requests.RequestException("boom"))
    )
    assert sb.set_spillover_threshold("http://127.0.0.1:5000", 2) is False


def test_run_concurrency_cell_and_recommendation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = iter(
        [
            {
                "ok": True,
                "ttft_s": 0.4,
                "wall_s": 1.2,
                "prompt_tokens": 1000,
                "cached_tokens": 800,
                "completion_tokens": 100,
                "host": "x570",
            },
            {
                "ok": True,
                "ttft_s": 0.8,
                "wall_s": 1.5,
                "prompt_tokens": 1000,
                "cached_tokens": 200,
                "completion_tokens": 100,
                "host": "gx10",
            },
        ]
    )
    seen_sids: list[str | None] = []

    def fake_stream(*a: Any, **k: Any) -> dict[str, Any]:
        seen_sids.append(k.get("session_id"))
        return next(calls)

    monkeypatch.setattr(sb, "stream_spillover_request", fake_stream)
    cell = sb.run_concurrency_cell(
        "http://127.0.0.1:5000",
        "local-llm",
        threshold=1,
        concurrency=2,
        prompt_tokens=200,
        shared_prefix=True,
    )
    assert len(set(seen_sids)) == 2 and all(seen_sids)
    assert cell["ok"] == 2
    assert cell["errors"] == 0
    assert cell["kv_cache_hit_pct"] == 50.0
    assert cell["host_split"] == {"gx10": 1, "x570": 1}

    # All-error cell hits zero prompt tokens & None mean_ttft
    monkeypatch.setattr(
        sb,
        "stream_spillover_request",
        lambda *a, **k: {"ok": False, "error": "503", "host": "unknown"},
    )
    err_cell = sb.run_concurrency_cell(
        "http://127.0.0.1:5000",
        "local-llm",
        threshold=2,
        concurrency=1,
        prompt_tokens=200,
        shared_prefix=False,
    )
    assert err_cell["ok"] == 0
    assert err_cell["errors"] == 1
    assert err_cell["mean_ttft_s"] is None
    assert err_cell["kv_cache_hit_pct"] == 0.0

    # Recommendation chooses error-free minimum makespan
    assert sb.recommend_threshold([err_cell]) is None
    best = sb.recommend_threshold(
        [
            {"threshold": 1, "errors": 0, "makespan_s": 5.0, "aggregate_tok_s": 80.0},
            {"threshold": 2, "errors": 0, "makespan_s": 4.0, "aggregate_tok_s": 95.0},
            {"threshold": 4, "errors": 1, "makespan_s": 1.0, "aggregate_tok_s": 120.0},
        ]
    )
    assert best == 2


def test_run_spillover_sweep_and_cli_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    set_calls: list[int] = []

    monkeypatch.setattr(sb, "get_spillover_threshold", lambda *a, **k: 8)

    def fake_set(url: str, threshold: int, **k: Any) -> bool:
        set_calls.append(threshold)
        return threshold != 99

    monkeypatch.setattr(sb, "set_spillover_threshold", fake_set)
    monkeypatch.setattr(
        sb,
        "run_concurrency_cell",
        lambda ep, m, *, threshold, concurrency, **k: {
            "threshold": threshold,
            "concurrency": concurrency,
            "requests": concurrency,
            "ok": concurrency,
            "errors": 0,
            "makespan_s": float(threshold + concurrency),
            "mean_ttft_s": 0.5,
            "p50_ttft_s": 0.5,
            "p95_ttft_s": 0.8,
            "aggregate_tok_s": 50.0,
            "prompt_tokens": 1000,
            "cached_tokens": 500,
            "completion_tokens": 100,
            "kv_cache_hit_pct": 50.0,
            "host_split": {"x570": concurrency},
        },
    )

    # Toggled mode restores original threshold (8) in finally
    out_file = tmp_path / "spill.json"
    rc = sb.main(
        [
            "--endpoint",
            "http://127.0.0.1:5000",
            "--thresholds",
            "1,2",
            "--concurrencies",
            "1,4",
            "--admin-url",
            "http://127.0.0.1:5000",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    assert set_calls == [1, 2, 8]
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["schema_version"] == "routing-snapshot-v2"
    assert data["kind"] == "spillover_sweep"
    assert data["mode"] == "toggled"
    assert data["recommended_threshold"] == 1
    assert "Wrote spillover sweep" in capsys.readouterr().out

    # Fixed mode without admin_url + default thresholds/concurrencies
    fixed = sb.run_spillover_sweep("http://127.0.0.1:5000")
    assert fixed["mode"] == "fixed"
    assert len(fixed["results"]) == len(sb.DEFAULT_THRESHOLDS) * len(
        sb.DEFAULT_CONCURRENCIES
    )

    # Admin URL provided but original threshold unknown & toggle rejected stays fixed
    set_calls.clear()
    monkeypatch.setattr(sb, "get_spillover_threshold", lambda *a, **k: None)
    not_toggled = sb.run_spillover_sweep(
        "http://127.0.0.1:5000",
        thresholds=[99],
        concurrencies=[1],
        admin_url="http://127.0.0.1:5000",
    )
    assert not_toggled["mode"] == "fixed"
    assert set_calls == [99]
