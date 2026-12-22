"""Pure routing analytics: AA v5.1 Pareto hull, cache-penalty curve, ssim cutoff, spillover, SpendLogs & Raven rubrics."""

from __future__ import annotations

from typing import Any

RAVEN_NUMERIC_RUBRICS = (
    "raven_delegation_quality",
    "raven_tool_efficiency",
    "hindsight_extraction_precision",
    "hindsight_llm_efficiency",
)
RAVEN_CATEGORICAL_RUBRICS = (
    "raven_task_completed",
    "raven_routing_regret",
    "raven_memory_helpfulness",
    "hindsight_consolidation_quality",
)
LOCAL_MODEL_GROUPS = (
    "local-llm",
    "local-llm-x570",
    "local-llm-gx10",
    "local-llm-vl",
    "local-llm-hass",
    "x570-llm",
    "x570-llm-vl",
    "x570-llm-hass",
    "gx10-llm",
    "gx10-llm-vl",
    "gx10-llm-hass",
    "local-embed",
    "local-classifier",
    "local-stt",
)


def compute_upper_pareto_hull(
    points: list[dict[str, Any]],
    *,
    cost_key: str = "index_total_cost_usd",
    score_key: str = "aaii_score",
) -> list[dict[str, Any]]:
    """Compute the upper convex hull of non-dominated ``(cost, score)`` models."""
    best_by_cost: dict[float, dict[str, Any]] = {}
    for pt in points:
        raw_cost = pt.get(cost_key)
        raw_score = pt.get(score_key)
        if not isinstance(raw_cost, (int, float)) or not isinstance(
            raw_score, (int, float)
        ):
            continue
        cost = float(raw_cost)
        score = float(raw_score)
        prev = best_by_cost.get(cost)
        if prev is None or score > float(prev[score_key]):
            best_by_cost[cost] = pt

    monotone: list[dict[str, Any]] = []
    max_score = float("-inf")
    for cost in sorted(best_by_cost):
        cand = best_by_cost[cost]
        score = float(cand[score_key])
        if score > max_score:
            monotone.append(cand)
            max_score = score

    hull: list[dict[str, Any]] = []
    for pt in monotone:
        x3 = float(pt[cost_key])
        y3 = float(pt[score_key])
        while len(hull) >= 2:
            x1, y1 = float(hull[-2][cost_key]), float(hull[-2][score_key])
            x2, y2 = float(hull[-1][cost_key]), float(hull[-1][score_key])
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross >= 0:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def parse_aaii_pareto_dataset(data: dict[str, Any]) -> dict[str, Any]:
    """Build model rows, upper convex hull winners, and dominated traps from AAII v5.1 JSON."""
    raw_scores = data.get("scores")
    scores: dict[str, Any] = raw_scores if isinstance(raw_scores, dict) else {}
    raw_costs = data.get("index_total_cost_usd")
    costs: dict[str, Any] = raw_costs if isinstance(raw_costs, dict) else {}
    raw_per_task = data.get("cost_per_task_usd")
    per_task: dict[str, Any] = raw_per_task if isinstance(raw_per_task, dict) else {}

    models: list[dict[str, Any]] = []
    for model_id, score in scores.items():
        if model_id not in costs:
            continue
        models.append(
            {
                "model": str(model_id),
                "aaii_score": float(score),
                "index_total_cost_usd": float(costs[model_id]),
                "cost_per_task_usd": float(per_task.get(model_id, 0.0)),
            }
        )
    models.sort(key=lambda m: (m["index_total_cost_usd"], -m["aaii_score"]))
    hull = compute_upper_pareto_hull(models)
    hull_names = {m["model"] for m in hull}
    for m in models:
        m["on_hull"] = m["model"] in hull_names
    return {
        "updated": str(data.get("_updated") or data.get("timestamp") or ""),
        "models": models,
        "hull": hull,
        "dominated": [m for m in models if not m["on_hull"]],
    }


def extract_cache_penalty_curve(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract Option 2B cache-penalty limit sweep points from ``phase4a_cache_sweep_report.json``."""
    a0 = data.get("A0_empirical_real_penalties")
    if not isinstance(a0, dict):
        return []
    first_bucket = next((v for v in a0.values() if isinstance(v, dict)), None)
    if first_bucket is None:
        return []
    block_map = first_bucket.get("tier1_to_tier2_block_rate_pct")
    if not isinstance(block_map, dict):
        return []
    raw_pstats = first_bucket.get("tier1_to_tier2_penalty")
    penalty_stats: dict[str, Any] = raw_pstats if isinstance(raw_pstats, dict) else {}
    p50 = penalty_stats.get("p50")
    p95 = penalty_stats.get("p95")

    rows: list[dict[str, Any]] = []
    for raw_lim, block_pct in block_map.items():
        try:
            limit = float(raw_lim)
            pct = float(block_pct)
        except TypeError, ValueError:
            continue
        rows.append(
            {
                "penalty_limit": limit,
                "block_rate_pct": round(pct, 2),
                "pass_rate_pct": round(100.0 - pct, 2),
                "p50_penalty": p50,
                "p95_penalty": p95,
            }
        )
    rows.sort(key=lambda r: r["penalty_limit"])
    return rows


def simulate_ssim_cutoff(tasks: list[dict[str, Any]], cutoff: float) -> dict[str, Any]:
    """Simulate Turn-0 Switchyard decision routing for ``cutoff`` in ``[0.0, 1.0]``."""
    valid = [t for t in tasks if isinstance(t, dict) and "capable_score" in t]
    if not valid:
        return {
            "cutoff": round(cutoff, 4),
            "tasks_total": 0,
            "local_count": 0,
            "cloud_count": 0,
            "local_offload_pct": 0.0,
            "mean_reward": 0.0,
            "capable_baseline_reward": 0.0,
            "reward_loss": 0.0,
            "total_cost_usd": 0.0,
            "capable_baseline_cost_usd": 0.0,
            "cost_savings_pct": 0.0,
            "breakdown": [],
        }

    local_count = 0
    reward_sum = 0.0
    baseline_reward_sum = 0.0
    cost_sum = 0.0
    baseline_cost_sum = 0.0
    breakdown: list[dict[str, Any]] = []

    for task in valid:
        score = float(task["capable_score"])
        loc_r = float(task.get("local_reward") or 0.0)
        cap_r = float(task.get("capable_reward") or 0.0)
        loc_c = float(task.get("local_cost_usd") or 0.0)
        cap_c = float(task.get("capable_cost_usd") or 0.0)

        routed_local = score < cutoff
        if routed_local:
            local_count += 1
            chosen_r, chosen_c, tier = loc_r, loc_c, "local"
        else:
            chosen_r, chosen_c, tier = cap_r, cap_c, "cloud"

        reward_sum += chosen_r
        baseline_reward_sum += cap_r
        cost_sum += chosen_c
        baseline_cost_sum += cap_c
        breakdown.append(
            {
                "task_id": str(task.get("task_id") or ""),
                "group": str(task.get("group") or ""),
                "capable_score": round(score, 4),
                "routed_tier": tier,
                "reward": chosen_r,
                "capable_reward": cap_r,
                "cost_usd": round(chosen_c, 6),
            }
        )

    n = len(valid)
    mean_r = reward_sum / n
    base_r = baseline_reward_sum / n
    savings_pct = (
        ((baseline_cost_sum - cost_sum) / baseline_cost_sum) * 100.0
        if baseline_cost_sum > 0
        else 0.0
    )
    return {
        "cutoff": round(cutoff, 4),
        "tasks_total": n,
        "local_count": local_count,
        "cloud_count": n - local_count,
        "local_offload_pct": round((local_count / n) * 100.0, 1),
        "mean_reward": round(mean_r, 4),
        "capable_baseline_reward": round(base_r, 4),
        "reward_loss": round(max(0.0, base_r - mean_r), 4),
        "total_cost_usd": round(cost_sum, 6),
        "capable_baseline_cost_usd": round(baseline_cost_sum, 6),
        "cost_savings_pct": round(savings_pct, 1),
        "breakdown": breakdown,
    }


def sweep_ssim_cutoffs(
    tasks: list[dict[str, Any]],
    cutoffs: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a grid of Turn-0 cutoffs (default ``0.50`` to ``0.95`` in ``0.05`` steps)."""
    grid = (
        cutoffs
        if cutoffs is not None
        else [round(0.50 + 0.05 * i, 2) for i in range(10)]
    )
    return [simulate_ssim_cutoff(tasks, c) for c in grid]


def summarize_spillover_sweep(data: dict[str, Any]) -> dict[str, Any]:
    """Summarize a ``spillover_sweep`` snapshot by threshold and compare against max threshold."""
    rows = [r for r in (data.get("results") or []) if isinstance(r, dict)]
    if not rows:
        return {
            "mode": str(data.get("mode") or "fixed"),
            "recommended_threshold": data.get("recommended_threshold"),
            "by_threshold": [],
            "rows": [],
        }

    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row.get("threshold") or 0), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for threshold in sorted(grouped):
        items = grouped[threshold]
        makespan_sum = round(sum(float(i.get("makespan_s") or 0.0) for i in items), 3)
        mean_tps = round(
            sum(float(i.get("aggregate_tok_s") or 0.0) for i in items) / len(items), 2
        )
        mean_cache = round(
            sum(float(i.get("kv_cache_hit_pct") or 0.0) for i in items) / len(items), 2
        )
        total_err = sum(int(i.get("errors") or 0) for i in items)
        host_totals: dict[str, int] = {}
        for item in items:
            raw_split = item.get("host_split")
            split: dict[str, Any] = raw_split if isinstance(raw_split, dict) else {}
            for host, cnt in split.items():
                host_totals[str(host)] = host_totals.get(str(host), 0) + int(cnt)
        summary_rows.append(
            {
                "threshold": threshold,
                "cells": len(items),
                "errors": total_err,
                "total_makespan_s": makespan_sum,
                "mean_aggregate_tok_s": mean_tps,
                "mean_kv_cache_hit_pct": mean_cache,
                "host_totals": host_totals,
            }
        )

    baseline_makespan = summary_rows[-1]["total_makespan_s"]
    for item in summary_rows:
        item["makespan_delta_vs_max_pct"] = (
            round(
                ((item["total_makespan_s"] - baseline_makespan) / baseline_makespan)
                * 100.0,
                1,
            )
            if baseline_makespan > 0
            else 0.0
        )

    return {
        "mode": str(data.get("mode") or "fixed"),
        "recommended_threshold": data.get("recommended_threshold"),
        "by_threshold": summary_rows,
        "rows": rows,
    }


def aggregate_spend_logs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate PostgreSQL ``LiteLLM_SpendLogs`` summary rows and verify zero LAN-only leaks."""
    total_calls = 0
    local_calls = 0
    cloud_calls = 0
    total_usd = 0.0
    lan_only_leaks = 0
    by_group: dict[str, dict[str, Any]] = {}

    for row in rows:
        if not isinstance(row, dict):
            continue
        group = str(row.get("model_group") or "unknown")
        calls = int(row.get("calls") or 0)
        usd = float(row.get("usd") or 0.0)
        leaks = int(row.get("lan_only_cloud_leaks") or 0)
        prompt_toks = int(row.get("prompt_tokens") or 0)
        comp_toks = int(row.get("completion_tokens") or 0)

        total_calls += calls
        total_usd += usd
        lan_only_leaks += leaks
        if group in LOCAL_MODEL_GROUPS or group.startswith(
            ("local-", "x570-", "gx10-")
        ):
            local_calls += calls
        else:
            cloud_calls += calls

        entry = by_group.setdefault(
            group,
            {
                "model_group": group,
                "calls": 0,
                "usd": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            },
        )
        entry["calls"] += calls
        entry["usd"] = round(entry["usd"] + usd, 6)
        entry["prompt_tokens"] += prompt_toks
        entry["completion_tokens"] += comp_toks

    local_pct = round((local_calls / total_calls) * 100.0, 1) if total_calls else 0.0
    return {
        "total_calls": total_calls,
        "local_calls": local_calls,
        "cloud_calls": cloud_calls,
        "local_pct": local_pct,
        "total_usd": round(total_usd, 6),
        "lan_only_cloud_leaks": lan_only_leaks,
        "zero_leak_verified": lan_only_leaks == 0,
        "by_model_group": sorted(
            by_group.values(), key=lambda r: (-r["usd"], -r["calls"])
        ),
    }


def aggregate_raven_rubrics(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Raven-1 trajectory and Hindsight memory Langfuse score records."""
    numeric_vals: dict[str, list[float]] = {k: [] for k in RAVEN_NUMERIC_RUBRICS}
    cat_counts: dict[str, dict[str, int]] = {k: {} for k in RAVEN_CATEGORICAL_RUBRICS}

    for sc in scores:
        if not isinstance(sc, dict):
            continue
        name = str(sc.get("name") or "")
        if name in numeric_vals:
            val = sc.get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                numeric_vals[name].append(float(val))
        elif name in cat_counts:
            label = sc.get("stringValue")
            if label is None:
                raw_val = sc.get("value")
                if isinstance(raw_val, bool):
                    label = "true" if raw_val else "false"
                elif isinstance(raw_val, (int, float)):
                    label = "true" if raw_val >= 0.5 else "false"
                else:
                    label = str(raw_val or "unknown")
            key = str(label)
            cat_counts[name][key] = cat_counts[name].get(key, 0) + 1

    numeric_summary = {
        name: {
            "count": len(vals),
            "mean": round(sum(vals) / len(vals), 2) if vals else None,
        }
        for name, vals in numeric_vals.items()
    }
    return {
        "numeric": numeric_summary,
        "categorical": cat_counts,
    }
