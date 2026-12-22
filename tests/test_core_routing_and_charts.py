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

    # Paginated observations + scores (exercise totalPages, short page, non-dict body, empty batch)
    obs_p1 = MagicMock(raise_for_status=MagicMock())
    obs_p1.json.return_value = {
        "data": [
            {
                "model": "x570-llm",
                "totalCost": 0.0,
                "usageDetails": {"input": 1000, "cached_tokens": 800, "output": 100},
            },
            {
                "model": "meta/muse-ember-1.1",
                "calculatedTotalCost": 0.01,
                "usageDetails": {
                    "input": 500,
                    "cache_read_input_tokens": 200,
                    "output": 50,
                },
            },
        ],
        "meta": {"totalPages": 1},
    }
    scores_p1 = MagicMock(raise_for_status=MagicMock())
    scores_p1.json.return_value = {
        "data": [
            {"name": "raven_delegation_quality", "value": 4.5},
            {"name": "raven_routing_regret", "stringValue": "appropriate"},
        ],
        "meta": {},
    }
    resps = iter([obs_p1, scores_p1])
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: next(resps))

    summary = rc.fetch_langfuse_summary(
        host="http://127.0.0.1:3001", public_key="pk", secret_key="sk", hours=24
    )
    assert summary["available"] is True
    assert summary["observations_count"] == 2
    assert summary["local_calls"] == 1 and summary["cloud_calls"] == 1
    assert summary["total_cost_usd"] == 0.01
    assert summary["rubrics"]["numeric"]["raven_delegation_quality"]["mean"] == 4.5

    # Multi-page break paths: natural max_pages exit, full->empty, and non-dict body
    full_page = MagicMock(raise_for_status=MagicMock())
    full_page.json.return_value = {"data": [{"model": "m"}] * 2, "meta": {}}
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: full_page)
    assert (
        len(
            rc._fetch_paginated_list(
                "http://127.0.0.1:3001/x", {}, {"limit": 2}, max_pages=1, timeout=1.0
            )
        )
        == 2
    )
    empty_page = MagicMock(raise_for_status=MagicMock())
    empty_page.json.return_value = {"data": []}
    it2 = iter([full_page, empty_page])
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: next(it2))
    assert (
        len(
            rc._fetch_paginated_list(
                "http://127.0.0.1:3001/x", {}, {"limit": 2}, max_pages=3, timeout=1.0
            )
        )
        == 2
    )

    nd_page = MagicMock(raise_for_status=MagicMock())
    nd_page.json.return_value = []
    monkeypatch.setattr(rc.requests, "get", lambda *a, **k: nd_page)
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

    # Raven rubrics aggregator (numeric, stringValue, bool, float, fallback str, ignore non-dict/unknown)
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
            {"name": "raven_routing_regret", "stringValue": "appropriate"},
        ]
    )
    assert rub["numeric"]["raven_delegation_quality"] == {"count": 1, "mean": 4.0}
    assert rub["categorical"]["raven_task_completed"] == {"true": 2, "false": 2}
    assert rub["categorical"]["raven_memory_helpfulness"] == {"unknown": 1}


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
