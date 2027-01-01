"""Unit tests for core/routing_client.py, core/routing_analytics.py, and core/charts.py (100% branch coverage)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from core import charts, routing_analytics as ra, routing_client as rc
from core.schemas import load_eval_candidate, load_harness_bench


def test_routing_client_dashboard_and_switchyard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_ROUTING_URL", raising=False)
    assert rc.resolve_router_url() == "https://llm-routing.vendeuvre.lan"
    assert rc.resolve_router_url("http://127.0.0.1:5000/") == "http://127.0.0.1:5000"

    assert rc._is_local_model(None) is False
    assert rc._is_local_model("openai/local-llm") is True
    assert rc._is_local_model("openai/gpt-6.2-sol") is False
    assert rc._safe_int(True) == 0 and rc._safe_int(42.9) == 42
    assert rc._safe_float(False) == 0.0 and rc._safe_float(1.5) == 1.5
    assert rc._parse_iso_timestamp(None) is None
    assert rc._parse_iso_timestamp("  ") is None
    assert rc._parse_iso_timestamp("not-a-date") is None
    assert rc._parse_iso_timestamp("2027-01-01T06:00:00Z") is not None
    assert rc._parse_iso_timestamp("2027-01-01T06:00:00") is not None
    assert rc._extract_score_trace_id({"traceId": " t1 "}) == "t1"
    assert rc._extract_score_trace_id({"subject": {"id": " t2 "}}) == "t2"
    assert rc._extract_score_trace_id({"subject": {"id": " "}}) == ""
    assert rc._extract_score_trace_id({}) == ""
    assert rc._is_litellm_observation({"name": "litellm_request"}) is True
    assert rc._is_litellm_observation({"metadata": {"scope.name": "litellm"}}) is True
    assert (
        rc._is_litellm_observation(
            {"metadata": {"resourceAttributes.service.name": "litellm"}}
        )
        is True
    )
    assert (
        rc._is_litellm_observation(
            {
                "name": "LLM call",
                "metadata": {"resourceAttributes.service.name": "hermes-agent"},
            }
        )
        is False
    )
    assert rc._is_litellm_observation({"name": "LLM call"}) is False

    ok_resp = MagicMock(raise_for_status=MagicMock())
    ok_resp.json.return_value = {"switchyard": {"total": 10}}
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: ok_resp)
    dash = rc.fetch_dashboard_stats("http://127.0.0.1:5000")
    assert dash["available"] is True and dash["data"]["switchyard"]["total"] == 10
    sw = rc.fetch_switchyard_config("http://127.0.0.1:5000")
    assert sw["available"] is True

    list_resp = MagicMock(raise_for_status=MagicMock())
    list_resp.json.return_value = [1, 2]
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: list_resp)
    assert rc.fetch_dashboard_stats("http://127.0.0.1:5000")["available"] is False
    assert rc.fetch_switchyard_config("http://127.0.0.1:5000")["available"] is False

    monkeypatch.setattr(
        rc.requests, "get", MagicMock(side_effect=requests.RequestException("down"))
    )
    assert rc.fetch_dashboard_stats("http://127.0.0.1:5000")["available"] is False
    assert rc.fetch_switchyard_config("http://127.0.0.1:5000")["available"] is False


def test_routing_client_langfuse_all_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LANGFUSE_HOST",
        "LANGFUSE_READ_PUBLIC_KEY",
        "LANGFUSE_READ_SECRET_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    unconf = rc.fetch_langfuse_summary()
    assert unconf["available"] is False and unconf["reason"] == "unconfigured"

    bad_host = rc.fetch_langfuse_summary(
        host="ftp://bad", public_key="pk", secret_key="sk"
    )
    assert bad_host["available"] is False and bad_host["reason"] == "invalid_host"

    # Cursor-paginated observations + per-rubric v3 scores; record every request
    # to assert canonical v4 URLs/fields, Hermes/LiteLLM dedup, cache_hit_pct
    # denominator (input + cached), router-aggregate-kpis/9999-12-31 exclusion,
    # and openrouter_billed_cost_usd folding.
    calls: list[tuple[str, dict[str, Any]]] = []

    def _resp(body: Any) -> MagicMock:
        r = MagicMock(raise_for_status=MagicMock())
        r.json.return_value = body
        return r

    obs_p1 = _resp(
        {
            "data": [
                # LiteLLM span for x570-llm (paired with Hermes duplicate below)
                {
                    "name": "litellm_request",
                    "traceId": "trace-local-1",
                    "model": "x570-llm",
                    "startTime": "2027-01-01T06:00:00.200Z",
                    "totalCost": 0.0,
                    "metadata": {"scope.name": "litellm"},
                    "usageDetails": {
                        "input": 1000,
                        "input_cached_tokens": 9000,
                        "output": 100,
                    },
                },
                # Duplicate Hermes span (same model + total prompt + output, 40ms earlier, diff traceId)
                {
                    "name": "LLM call",
                    "traceId": "trace-hermes-dup-1",
                    "model": "x570-llm",
                    "startTime": "2027-01-01T06:00:00.160Z",
                    "totalCost": None,
                    "metadata": {"resourceAttributes.service.name": "hermes-agent"},
                    "usageDetails": {
                        "input": 1000,
                        "cache_read_input_tokens": 9000,
                        "output": 100,
                    },
                },
                # LiteLLM span for openrouter-auto with $0.00 obs cost (billed via score)
                {
                    "name": "litellm_request",
                    "traceId": "trace-or-1",
                    "model": "openrouter-auto",
                    "startTime": "2027-01-01T06:01:00.100Z",
                    "totalCost": 0.0,
                    "metadata": {"scope.name": "litellm"},
                    "usageDetails": {
                        "input": 500,
                        "cache_creation_input_tokens": 500,
                        "output": 50,
                    },
                },
                # Duplicate Hermes span on SAME traceId as trace-or-1
                {
                    "name": "LLM call",
                    "traceId": "trace-or-1",
                    "model": "openrouter-auto",
                    "startTime": "2027-01-01T06:01:00.050Z",
                    "totalCost": None,
                    "usageDetails": {
                        "input": 1000,
                        "output": 50,
                    },
                },
                # Already-priced cloud observation (should NOT be double-counted by OR score)
                {
                    "name": "litellm_request",
                    "traceId": "trace-priced-1",
                    "model": "meta/muse-ember-1.1",
                    "startTime": "2027-01-01T06:02:00.000Z",
                    "calculatedTotalCost": 0.01,
                    "usageDetails": {
                        "input": 500,
                        "cached_tokens": 500,
                        "output": 50,
                    },
                },
            ],
            "meta": {"cursor": "obs-cursor-1"},
        }
    )
    obs_p2 = _resp(
        {
            "data": [
                # Non-LiteLLM direct span (e.g. direct planner or >5s away) MUST be kept
                {
                    "name": "LLM call",
                    "traceId": "",
                    "model": "x570-llm",
                    "startTime": "2027-01-01T06:10:00.000Z",
                    "totalCost": 0.0,
                    "usageDetails": {"input": 500, "output": 5},
                }
            ],
            "meta": {},
        }
    )

    score_pages_by_name: dict[str, list[MagicMock]] = {
        "raven_delegation_quality": [
            _resp(
                {
                    "data": [
                        {
                            "id": "sc-1",
                            "name": "raven_delegation_quality",
                            "dataType": "NUMERIC",
                            "value": 4.5,
                            "timestamp": "2027-01-01T06:05:00Z",
                            "metadata": {},
                            "subject": {"kind": "trace", "id": "trace-1"},
                        },
                        # Duplicate ID should be deduped
                        {
                            "id": "sc-1",
                            "name": "raven_delegation_quality",
                            "dataType": "NUMERIC",
                            "value": 4.5,
                            "timestamp": "2027-01-01T06:05:00Z",
                            "subject": {"kind": "trace", "id": "trace-1"},
                        },
                        # Polluting router-aggregate-kpis & 9999-12-31 rows MUST be filtered out
                        {
                            "id": "sc-kpi",
                            "name": "raven_delegation_quality",
                            "dataType": "NUMERIC",
                            "value": 0.0,
                            "timestamp": "2027-01-01T06:05:00Z",
                            "subject": {"kind": "trace", "id": "router-aggregate-kpis"},
                        },
                        {
                            "id": "sc-future",
                            "name": "raven_delegation_quality",
                            "dataType": "NUMERIC",
                            "value": 0.0,
                            "timestamp": "9999-12-31T23:59:59.000Z",
                            "subject": {"kind": "trace", "id": "trace-future"},
                        },
                    ],
                    "meta": {"limit": 100, "cursor": "scores-cursor-1"},
                }
            ),
            _resp({"data": [], "meta": {"limit": 100}}),
        ],
        "raven_routing_regret": [
            _resp(
                {
                    "data": [
                        {
                            "name": "raven_routing_regret",
                            "dataType": "CATEGORICAL",
                            "value": "appropriate",
                            "timestamp": "2027-01-01T06:05:00Z",
                            "subject": {"kind": "trace", "id": "trace-1"},
                        }
                    ],
                    "meta": {"limit": 100},
                }
            )
        ],
        "raven_task_completed": [
            _resp(
                {
                    "data": [
                        {
                            "id": "sc-tc-1",
                            "name": "raven_task_completed",
                            "dataType": "NUMERIC",
                            "value": 0.92,
                            "timestamp": "2027-01-01T06:05:00Z",
                            "subject": {"kind": "trace", "id": "trace-2"},
                        }
                    ],
                    "meta": {"limit": 100},
                }
            )
        ],
        "openrouter_billed_cost_usd": [
            _resp(
                {
                    "data": [
                        # Folds into existing openrouter-auto bucket
                        {
                            "id": "or-1",
                            "name": "openrouter_billed_cost_usd",
                            "dataType": "NUMERIC",
                            "value": 0.0025,
                            "timestamp": "2027-01-01T06:01:05Z",
                            "metadata": {"requested_model": "openrouter-auto"},
                            "subject": {"kind": "trace", "id": "trace-or-1"},
                        },
                        # Already priced on trace-priced-1 -> skipped (no double count)
                        {
                            "id": "or-dup-priced",
                            "name": "openrouter_billed_cost_usd",
                            "dataType": "NUMERIC",
                            "value": 0.01,
                            "timestamp": "2027-01-01T06:02:05Z",
                            "metadata": {"requested_model": "meta/muse-ember-1.1"},
                            "subject": {"kind": "trace", "id": "trace-priced-1"},
                        },
                        # Zero cost -> ignored
                        {
                            "id": "or-zero",
                            "name": "openrouter_billed_cost_usd",
                            "dataType": "NUMERIC",
                            "value": 0.0,
                            "timestamp": "2027-01-01T06:02:10Z",
                            "subject": {"kind": "trace", "id": "trace-zero"},
                        },
                        # Creates new bucket when observation fell outside page window
                        {
                            "id": "or-older",
                            "name": "openrouter_billed_cost_usd",
                            "dataType": "NUMERIC",
                            "value": 0.05,
                            "timestamp": "2026-12-31T12:00:00Z",
                            "metadata": {
                                "openrouter_served_model": "openai/gpt-6.2-sol"
                            },
                            "subject": {"kind": "trace", "id": "trace-older"},
                        },
                    ],
                    "meta": {"limit": 100},
                }
            )
        ],
    }

    obs_iter = iter([obs_p1, obs_p2])
    score_iters = {k: iter(v) for k, v in score_pages_by_name.items()}

    def _recording_get(url: str, **kwargs: Any) -> MagicMock:
        params = dict(kwargs.get("params") or {})
        calls.append((url, params))
        if url.endswith("/v2/observations"):
            return next(obs_iter)
        score_name = str(params.get("name") or "")
        if score_name in score_iters:
            return next(score_iters[score_name])
        return _resp({"data": [], "meta": {"limit": 100}})

    monkeypatch.setattr(rc.requests, "get", _recording_get)

    summary = rc.fetch_langfuse_summary(
        host="http://127.0.0.1:3001", public_key="pk", secret_key="sk", hours=24
    )
    assert summary["available"] is True
    # 6 raw observations - 2 Hermes duplicates = 4 unique observations
    assert summary["observations_count"] == 4
    assert summary["deduplicated_count"] == 2
    # 1 delegation + 1 regret + 1 task_completed + 4 OR cost rows = 7 filtered scores
    assert summary["scores_count"] == 7
    assert summary["local_calls"] == 2 and summary["cloud_calls"] == 2
    # Total cost = 0.01 (obs) + 0.0025 (or-1) + 0.05 (or-older) = 0.0625
    assert summary["total_cost_usd"] == 0.0625
    # Uncached prompt = 1000 + (500+500) + 500 + 500 = 3000; cached = 9000 + 500 = 9500
    # cache_hit_pct = 9500 / (3000 + 9500) * 100 = 76.0% (NOT clamped to 100%!)
    assert summary["prompt_tokens"] == 3000
    assert summary["cached_tokens"] == 9500
    assert summary["cache_hit_pct"] == 76.0
    by_model_map = {row["model"]: row for row in summary["by_model"]}
    assert by_model_map["openrouter-auto"]["cost_usd"] == 0.0025
    assert by_model_map["openai/gpt-6.2-sol"]["cost_usd"] == 0.05
    assert by_model_map["meta/muse-ember-1.1"]["cost_usd"] == 0.01
    assert summary["rubrics"]["numeric"]["raven_delegation_quality"]["mean"] == 4.5
    assert summary["rubrics"]["categorical"]["raven_routing_regret"] == {
        "appropriate": 1
    }
    assert summary["rubrics"]["categorical"]["raven_task_completed"] == {"true": 1}

    obs_calls = [p for u, p in calls if u.endswith("/v2/observations")]
    score_calls = [p for u, p in calls if u.endswith("/v3/scores")]
    assert len(obs_calls) == 2
    assert obs_calls[0]["fields"] == "core,basic,usage,model,metadata"
    assert obs_calls[1]["cursor"] == "obs-cursor-1"
    assert {p["name"] for p in score_calls} == set(rc.LANGFUSE_TRACKED_SCORE_NAMES)
    assert all(p["fields"] == "details,subject" for p in score_calls)
    assert all("toTimestamp" in p for p in score_calls)
    assert any(p.get("cursor") == "scores-cursor-1" for p in score_calls)
    assert all("page" not in params for _, params in calls)

    # Dedup edge: two identical LiteLLM spans followed by two client spans exercises used_litellm skip
    dedup_edge, dropped_edge = rc._deduplicate_observations(
        [
            {
                "name": "litellm_request",
                "traceId": "t-a",
                "model": "x570-llm",
                "startTime": "2027-01-01T06:00:00Z",
                "usageDetails": {"input": 100, "output": 10},
            },
            {
                "name": "litellm_request",
                "traceId": "t-b",
                "model": "x570-llm",
                "startTime": "2027-01-01T06:00:01Z",
                "usageDetails": {"input": 100, "output": 10},
            },
            {
                "name": "LLM call",
                "traceId": "c-unmatched",
                "model": "x570-llm",
                "startTime": "2027-01-01T06:05:00Z",
                "usageDetails": {"input": 999, "output": 50},
            },
            {
                "name": "LLM call",
                "traceId": "c-a",
                "model": "x570-llm",
                "startTime": "2027-01-01T06:00:00Z",
                "usageDetails": {"input": 100, "output": 10},
            },
            {
                "name": "LLM call",
                "traceId": "c-b",
                "model": "x570-llm",
                "startTime": "2027-01-01T06:00:01Z",
                "usageDetails": {"input": 100, "output": 10},
            },
        ]
    )
    assert len(dedup_edge) == 3 and dropped_edge == 2

    # Cursor paging: natural max_pages exit while cursor is still present
    full_page = _resp({"data": [{"model": "m"}] * 2, "meta": {"cursor": "c1"}})
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: full_page)
    assert (
        len(
            rc._fetch_paginated_list(
                "http://127.0.0.1:3001/x", {}, {"limit": 2}, max_pages=1, timeout=1.0
            )
        )
        == 2
    )
    # Empty page WITH cursor keeps paging (bounded by max_pages), then stops
    # when the following page has no cursor.
    empty_cursor = _resp({"data": [], "meta": {"cursor": "c2"}})
    done_page = _resp({"data": [{"model": "m2"}], "meta": {}})
    it2 = iter([full_page, empty_cursor, done_page])
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: next(it2))
    assert (
        len(
            rc._fetch_paginated_list(
                "http://127.0.0.1:3001/x", {}, {"limit": 2}, max_pages=3, timeout=1.0
            )
        )
        == 3
    )
    # Empty page WITHOUT cursor stops immediately.
    empty_page = _resp({"data": [], "meta": {}})
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: empty_page)
    assert (
        rc._fetch_paginated_list(
            "http://127.0.0.1:3001/x", {}, {"limit": 2}, max_pages=3, timeout=1.0
        )
        == []
    )
    # Non-dict body stops cleanly.
    nd_page = _resp([])
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: nd_page)
    assert (
        rc._fetch_paginated_list(
            "http://127.0.0.1:3001/x", {}, {"limit": 2}, max_pages=1, timeout=1.0
        )
        == []
    )
    # Non-list `data` and non-dict `meta` are tolerated (no items, no cursor).
    weird_page = _resp({"data": "not-a-list", "meta": "not-a-dict"})
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: weird_page)
    assert (
        rc._fetch_paginated_list(
            "http://127.0.0.1:3001/x", {}, {"limit": 2}, max_pages=1, timeout=1.0
        )
        == []
    )

    # Zero prompt tokens / zero observations branch
    empty_obs = MagicMock(raise_for_status=MagicMock())
    empty_obs.json.return_value = {"data": []}
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: empty_obs)
    zero_sum = rc.fetch_langfuse_summary(
        host="http://127.0.0.1:3001", public_key="pk", secret_key="sk"
    )
    assert zero_sum["available"] is True and zero_sum["local_offload_pct"] == 0.0

    # Request error fail-open
    monkeypatch.setattr(
        rc.requests, "get", MagicMock(side_effect=requests.RequestException("503"))
    )
    err_sum = rc.fetch_langfuse_summary(
        host="http://127.0.0.1:3001", public_key="pk", secret_key="sk"
    )
    assert err_sum["available"] is False and err_sum["reason"] == "request_error"


def test_routing_analytics_all_functions() -> None:
    # Pareto hull with duplicates, invalid rows, and dominated verbose traps
    aaii = {
        "_updated": "2026-12-19",
        "scores": {
            "meta/muse-ember-1.1": 37.0,
            "deepseek/deepseek-v4.1-flash": 38.0,
            "openai/gpt-6.2-sol": 54.0,
            "google/gemini-helium": 55.0,
            "google/gemini-4-neon": 59.0,
            "no-cost": 40.0,
        },
        "index_total_cost_usd": {
            "meta/muse-ember-1.1": 73.64,
            "deepseek/deepseek-v4.1-flash": 608.88,
            "openai/gpt-6.2-sol": 1014.39,
            "google/gemini-helium": 4271.67,
            "google/gemini-4-neon": 7688.96,
        },
        "cost_per_task_usd": {"meta/muse-ember-1.1": 0.0882},
    }
    ds = ra.parse_aaii_pareto_dataset(aaii)
    assert [h["model"] for h in ds["hull"]] == [
        "meta/muse-ember-1.1",
        "openai/gpt-6.2-sol",
        "google/gemini-4-neon",
    ]
    assert any(m["model"] == "deepseek/deepseek-v4.1-flash" for m in ds["dominated"])

    # Direct hull edge cases: non-numeric skipped, same-cost dedup keeping higher score, lower-score monotone skip
    hull_edge = ra.compute_upper_pareto_hull(
        [
            {"index_total_cost_usd": "bad", "aaii_score": 10},
            {"index_total_cost_usd": 10, "aaii_score": 30},
            {"index_total_cost_usd": 10, "aaii_score": 35},
            {"index_total_cost_usd": 10, "aaii_score": 25},
            {"index_total_cost_usd": 20, "aaii_score": 30},
            {"index_total_cost_usd": 30, "aaii_score": 50},
            {"index_total_cost_usd": 100, "aaii_score": 55},
        ]
    )
    assert [p["index_total_cost_usd"] for p in hull_edge] == [10, 30, 100]

    # Cache penalty curve
    assert ra.extract_cache_penalty_curve({}) == []
    assert (
        ra.extract_cache_penalty_curve({"A0_empirical_real_penalties": {"a": "bad"}})
        == []
    )
    assert (
        ra.extract_cache_penalty_curve({"A0_empirical_real_penalties": {"a": {}}}) == []
    )
    curve = ra.extract_cache_penalty_curve(
        {
            "A0_empirical_real_penalties": {
                "all": {
                    "tier1_to_tier2_penalty": {"p50": 4.83, "p95": 12.57},
                    "tier1_to_tier2_block_rate_pct": {
                        "5": 47.55,
                        "1": 100.0,
                        "bad": "x",
                    },
                }
            }
        }
    )
    assert [c["penalty_limit"] for c in curve] == [1.0, 5.0]

    # ssim cutoff simulator + sweep
    assert ra.simulate_ssim_cutoff([], 0.75)["tasks_total"] == 0
    tasks = [
        {
            "task_id": "t1",
            "group": "easy",
            "capable_score": 0.2,
            "local_reward": 1.0,
            "local_cost_usd": 0.0,
            "capable_reward": 1.0,
            "capable_cost_usd": 0.01,
        },
        {
            "task_id": "t2",
            "group": "hard",
            "capable_score": 0.8,
            "local_reward": 0.0,
            "local_cost_usd": 0.0,
            "capable_reward": 1.0,
            "capable_cost_usd": 0.02,
        },
    ]
    sim = ra.simulate_ssim_cutoff(tasks, 0.70)
    assert sim["local_offload_pct"] == 50.0
    assert sim["reward_loss"] == 0.0
    assert sim["cost_savings_pct"] == 33.3
    zero_cost = ra.simulate_ssim_cutoff(
        [
            {
                "task_id": "z",
                "capable_score": 0.5,
                "local_reward": 1,
                "capable_reward": 1,
                "capable_cost_usd": 0.0,
            }
        ],
        0.5,
    )
    assert zero_cost["cost_savings_pct"] == 0.0
    assert len(ra.sweep_ssim_cutoffs(tasks)) == 10
    assert len(ra.sweep_ssim_cutoffs(tasks, [0.6, 0.8])) == 2

    # Spillover sweep summary
    assert ra.summarize_spillover_sweep({})["by_threshold"] == []
    sp = ra.summarize_spillover_sweep(
        {
            "mode": "toggled",
            "recommended_threshold": 2,
            "results": [
                {
                    "threshold": 2,
                    "concurrency": 4,
                    "makespan_s": 5.0,
                    "aggregate_tok_s": 100.0,
                    "kv_cache_hit_pct": 80.0,
                    "errors": 0,
                    "host_split": {"x570": 2, "gx10": 2},
                },
                {
                    "threshold": 8,
                    "concurrency": 4,
                    "makespan_s": 10.0,
                    "aggregate_tok_s": 50.0,
                    "kv_cache_hit_pct": 90.0,
                    "errors": 0,
                    "host_split": {"x570": 4},
                },
            ],
        }
    )
    assert sp["by_threshold"][0]["makespan_delta_vs_max_pct"] == -50.0
    sp_zero = ra.summarize_spillover_sweep(
        {"results": [{"threshold": 1, "makespan_s": 0.0}]}
    )
    assert sp_zero["by_threshold"][0]["makespan_delta_vs_max_pct"] == 0.0

    # SpendLogs aggregator
    assert ra.aggregate_spend_logs([])["local_pct"] == 0.0
    spend = ra.aggregate_spend_logs(
        [
            "skip",
            {
                "model_group": "x570-llm",
                "calls": 100,
                "usd": 0.0,
                "prompt_tokens": 5000,
                "completion_tokens": 500,
                "lan_only_cloud_leaks": 0,
            },
            {
                "model_group": "openrouter-auto",
                "calls": 25,
                "usd": 0.12,
                "prompt_tokens": 2000,
                "completion_tokens": 300,
                "lan_only_cloud_leaks": 0,
            },
        ]
    )
    assert spend["local_pct"] == 80.0 and spend["zero_leak_verified"] is True

    # Raven rubrics aggregator (v3 typed value: numeric/bool/string, plus:)
    # legacy stringValue fallback, ignore non-dict/unknown/bool-numeric
    rub = ra.aggregate_raven_rubrics(
        [
            "ignore",
            {"name": "unknown_score", "value": 1},
            {"name": "raven_delegation_quality", "value": 4},
            {"name": "raven_delegation_quality", "value": True},
            {"name": "raven_task_completed", "value": True},
            {"name": "raven_task_completed", "value": False},
            {"name": "raven_task_completed", "value": 1.0},
            {"name": "raven_task_completed", "value": 0.0},
            {"name": "raven_memory_helpfulness", "value": None},
            {"name": "raven_routing_regret", "value": "appropriate"},
            {"name": "raven_routing_regret", "stringValue": "legacy"},
        ]
    )
    assert rub["numeric"]["raven_delegation_quality"] == {"count": 1, "mean": 4.0}
    assert rub["categorical"]["raven_task_completed"] == {"true": 2, "false": 2}
    assert rub["categorical"]["raven_memory_helpfulness"] == {"unknown": 1}
    assert rub["categorical"]["raven_routing_regret"] == {
        "appropriate": 1,
        "legacy": 1,
    }


def test_charts_all_builders_data_and_empty() -> None:
    rec_a = load_eval_candidate(
        {
            "label": "A",
            "speed": {
                "curves": [
                    {"target_ctx": 4096, "prefill_tok_s": 1000, "decode_tok_s": 50},
                    {"target_ctx": 65536, "prefill_tok_s": 1200, "decode_tok_s": 60},
                ],
                "prefix_cache": {"speedup": 2.0},
                "concurrency": [
                    {"concurrency": 1, "aggregate_tok_s": 40},
                    {"concurrency": 8, "aggregate_tok_s": 50},
                ],
            },
            "ocr": {
                "mean_wall_s": 10.0,
                "per_page": [
                    {"page_id": "p1", "cer": 0.02},
                    {"page_id": "p2", "cer": None},
                ],
            },
            "mrcr": {"per_task": [{"id": "mrcr8-64k-0", "ratio": 1.0}]},
            "hass": {"mean_ttft_s": 0.8},
        }
    )
    rec_b = load_eval_candidate(
        {
            "label": "B",
            "speed": {
                "curves": [
                    {"target_ctx": 4096, "prefill_tok_s": 1600, "decode_tok_s": 87},
                    {"target_ctx": 65536, "prefill_tok_s": 1800, "decode_tok_s": 136},
                ],
                "prefix_cache": {"speedup": 21.0},
                "concurrency": [{"concurrency": 8, "aggregate_tok_s": 55}],
            },
            "ocr": {"mean_wall_s": 6.0, "per_page": [{"page_id": "p1", "cer": 0.01}]},
            "mrcr": {"per_task": [{"id": "mrcr8-64k-0", "ratio": 1.0}]},
            "hass": {"mean_ttft_s": 0.4},
        }
    )
    rec_empty = load_eval_candidate({"label": "Empty", "speed": {}})

    # Empty & populated paths for every chart builder
    assert len(charts.build_prefill_decode_chart([]).data) == 0
    assert len(charts.build_prefill_decode_chart([rec_empty]).data) == 0
    assert (
        len(
            charts.build_prefill_decode_chart(
                [rec_a, rec_empty], metric="prefill_tok_s"
            ).data
        )
        == 1
    )

    assert len(charts.build_concurrency_scaling_chart([]).data) == 0
    assert len(charts.build_concurrency_scaling_chart([rec_empty]).data) == 0
    assert len(charts.build_concurrency_scaling_chart([rec_a, rec_empty]).data) == 1

    assert len(charts.build_spillover_sweep_chart([]).data) == 0
    assert (
        len(
            charts.build_spillover_sweep_chart(
                [{"threshold": 2, "concurrency": 4, "makespan_s": 5.0}]
            ).data
        )
        == 1
    )

    assert len(charts.build_ocr_heatmap_chart([]).data) == 0
    assert len(charts.build_ocr_heatmap_chart([rec_a, rec_b, rec_empty]).data) == 1

    assert len(charts.build_mrcr_bar_chart([rec_empty]).data) == 0
    assert len(charts.build_mrcr_bar_chart([rec_a, rec_empty]).data) == 1

    assert len(charts.build_ab_delta_chart(rec_empty, rec_empty).data) == 0
    assert len(charts.build_ab_delta_chart(rec_a, rec_b).data) == 1

    # Harness charts
    h_rec = load_harness_bench(
        {
            "metadata": {"model": "x570-llm", "tasks": ["t1"]},
            "summary": {
                "by_harness": {
                    "pi": {
                        "mean_duration_s": 60.0,
                        "mean_cache_hit_ratio": 0.91,
                        "total_cost_usd": 0.0,
                    },
                    "missing_vals": {},
                }
            },
        }
    )
    assert len(charts.build_harness_crossover_chart([]).data) == 0
    assert len(charts.build_harness_crossover_chart([h_rec]).data) == 1
    assert len(charts.build_harness_cache_cost_chart([]).data) == 0
    assert len(charts.build_harness_cache_cost_chart([h_rec]).data) == 1

    # Routing charts
    assert len(charts.build_pareto_hull_chart({}).data) == 0
    pareto_ds = ra.parse_aaii_pareto_dataset(
        {
            "scores": {"a": 37, "b": 38, "c": 54},
            "index_total_cost_usd": {"a": 73, "b": 600, "c": 1014},
        }
    )
    assert len(charts.build_pareto_hull_chart(pareto_ds).data) == 2
    pareto_hull_only = ra.parse_aaii_pareto_dataset(
        {"scores": {"a": 37}, "index_total_cost_usd": {"a": 73}}
    )
    assert len(charts.build_pareto_hull_chart(pareto_hull_only).data) == 1

    assert len(charts.build_cache_penalty_chart([]).data) == 0
    assert (
        len(
            charts.build_cache_penalty_chart(
                [{"penalty_limit": 5.0, "block_rate_pct": 47.5}]
            ).data
        )
        == 1
    )

    assert len(charts.build_ssim_cutoff_chart([]).data) == 0
    sweep = [{"cutoff": 0.65, "cost_savings_pct": 41.3, "reward_loss": 0.0}]
    assert len(charts.build_ssim_cutoff_chart(sweep).data) == 2
    assert len(charts.build_ssim_cutoff_chart(sweep, selected_cutoff=0.65).data) == 2

    assert len(charts.build_spend_breakdown_chart({}).data) == 0
    assert (
        len(
            charts.build_spend_breakdown_chart(
                {
                    "by_model_group": [
                        {"model_group": "x570-llm", "calls": 100, "usd": 0.0}
                    ]
                }
            ).data
        )
        == 1
    )
