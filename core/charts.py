"""Dark-theme Plotly figure builders for all 4 Benchmark UI v2 tabs."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from core.schemas import EvalCandidateRecord, HarnessBenchRecord

DARK_PALETTE = (
    "#34d399",  # emerald
    "#38bdf8",  # cyan
    "#f59e0b",  # amber
    "#a78bfa",  # violet
    "#fb7185",  # rose
    "#2dd4bf",  # teal
)


def _base_layout(
    fig: go.Figure, *, title: str, xaxis: str = "", yaxis: str = ""
) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=title,
        xaxis_title=xaxis,
        yaxis_title=yaxis,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        margin={"l": 48, "r": 24, "t": 48, "b": 48},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def _empty_figure(title: str, message: str = "No data available") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#94a3b8"},
    )
    return _base_layout(fig, title=title)


def build_prefill_decode_chart(
    records: list[EvalCandidateRecord], *, metric: str = "decode_tok_s"
) -> go.Figure:
    """Plot prefill or decode tok/s across context lengths for selected candidates."""
    title = (
        "Prefill Speed vs Context"
        if metric == "prefill_tok_s"
        else "Decode Speed vs Context"
    )
    if not records:
        return _empty_figure(title)

    fig = go.Figure()
    plotted = 0
    for idx, rec in enumerate(records):
        curves = sorted(
            [
                c
                for c in (rec.speed.get("curves") or [])
                if isinstance(c, dict) and c.get(metric) is not None
            ],
            key=lambda c: int(c.get("target_ctx") or 0),
        )
        if not curves:
            continue
        plotted += 1
        fig.add_trace(
            go.Scatter(
                x=[int(c["target_ctx"]) for c in curves],
                y=[float(c[metric]) for c in curves],
                mode="lines+markers",
                name=rec.label,
                line={"color": DARK_PALETTE[idx % len(DARK_PALETTE)], "width": 2.5},
            )
        )
    if plotted == 0:
        return _empty_figure(title)
    return _base_layout(
        fig, title=title, xaxis="Target Context (tokens)", yaxis="Tokens / sec"
    )


def build_concurrency_scaling_chart(records: list[EvalCandidateRecord]) -> go.Figure:
    """Plot aggregate tok/s across concurrency C=1..8 for selected candidates."""
    title = "Concurrency Scaling (Aggregate tok/s)"
    if not records:
        return _empty_figure(title)

    fig = go.Figure()
    plotted = 0
    for idx, rec in enumerate(records):
        rows = rec.concurrency_rows()
        if not rows:
            continue
        plotted += 1
        fig.add_trace(
            go.Scatter(
                x=[int(r["concurrency"]) for r in rows],
                y=[float(r.get("aggregate_tok_s") or 0.0) for r in rows],
                mode="lines+markers",
                name=rec.label,
                line={"color": DARK_PALETTE[idx % len(DARK_PALETTE)], "width": 2.5},
            )
        )
    if plotted == 0:
        return _empty_figure(title)
    return _base_layout(
        fig, title=title, xaxis="Concurrent Slots (C)", yaxis="Aggregate tok/s"
    )


def build_spillover_sweep_chart(rows: list[dict[str, Any]]) -> go.Figure:
    """Plot makespan wall-time curves per spillover threshold across concurrency levels."""
    title = "StickyQfnRouter Spillover Sweep (Makespan vs Concurrency)"
    valid = [r for r in rows if isinstance(r, dict)]
    if not valid:
        return _empty_figure(title)

    by_t: dict[int, list[dict[str, Any]]] = {}
    for row in valid:
        by_t.setdefault(int(row.get("threshold") or 0), []).append(row)

    fig = go.Figure()
    for idx, threshold in enumerate(sorted(by_t)):
        pts = sorted(by_t[threshold], key=lambda r: int(r.get("concurrency") or 0))
        fig.add_trace(
            go.Scatter(
                x=[int(p.get("concurrency") or 0) for p in pts],
                y=[float(p.get("makespan_s") or 0.0) for p in pts],
                mode="lines+markers",
                name=f"threshold={threshold}",
                line={"color": DARK_PALETTE[idx % len(DARK_PALETTE)], "width": 2.5},
            )
        )
    return _base_layout(fig, title=title, xaxis="Concurrency (C)", yaxis="Makespan (s)")


def build_ocr_heatmap_chart(records: list[EvalCandidateRecord]) -> go.Figure:
    """Build Candidate x Gold Page CER heatmap for DIVORCE-IA FR+JA OCR."""
    title = "DIVORCE-IA Vision OCR CER Heatmap (Lower is Better)"
    pages_order: list[str] = []
    valid_recs: list[EvalCandidateRecord] = []
    for rec in records:
        per_page = rec.ocr.get("per_page") if isinstance(rec.ocr, dict) else None
        if isinstance(per_page, list) and per_page:
            valid_recs.append(rec)
            for p in per_page:
                if (
                    isinstance(p, dict)
                    and p.get("page_id")
                    and p["page_id"] not in pages_order
                ):
                    pages_order.append(str(p["page_id"]))
    if not valid_recs or not pages_order:
        return _empty_figure(title)

    z_rows: list[list[float | None]] = []
    for rec in valid_recs:
        page_map = {
            str(p["page_id"]): p.get("cer")
            for p in rec.ocr.get("per_page", [])
            if isinstance(p, dict) and p.get("page_id")
        }
        row_vals: list[float | None] = []
        for pid in pages_order:
            val = page_map.get(pid)
            row_vals.append(float(val) if isinstance(val, (int, float)) else None)
        z_rows.append(row_vals)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_rows,
            x=pages_order,
            y=[r.label for r in valid_recs],
            colorscale="RdYlGn_r",
            zmin=0.0,
            zmax=0.1,
            colorbar={"title": "CER"},
        )
    )
    return _base_layout(fig, title=title, xaxis="OCR Gold Page", yaxis="Candidate")


def build_mrcr_bar_chart(records: list[EvalCandidateRecord]) -> go.Figure:
    """Build grouped MRCR exact-recall / ratio bar chart across candidates."""
    title = "Long-Context MRCR Recall by Context Bin"
    fig = go.Figure()
    plotted = 0
    for idx, rec in enumerate(records):
        tasks = rec.mrcr.get("per_task") if isinstance(rec.mrcr, dict) else None
        if not isinstance(tasks, list) or not tasks:
            continue
        plotted += 1
        fig.add_trace(
            go.Bar(
                name=rec.label,
                x=[str(t.get("id") or "") for t in tasks if isinstance(t, dict)],
                y=[float(t.get("ratio") or 0.0) for t in tasks if isinstance(t, dict)],
                marker_color=DARK_PALETTE[idx % len(DARK_PALETTE)],
            )
        )
    if plotted == 0:
        return _empty_figure(title)
    fig.update_layout(barmode="group", yaxis={"range": [0, 1.08]})
    return _base_layout(fig, title=title, xaxis="MRCR Task Bin", yaxis="Recall Ratio")


def build_ab_delta_chart(
    cand_a: EvalCandidateRecord, cand_b: EvalCandidateRecord
) -> go.Figure:
    """Plot percentage deltas from Candidate A (baseline) to Candidate B (challenger)."""
    metrics: list[tuple[str, float | None, float | None, bool]] = [
        (
            "4K Decode",
            cand_a.curve_at(4096).get("decode_tok_s"),
            cand_b.curve_at(4096).get("decode_tok_s"),
            True,
        ),
        (
            "64K Decode",
            cand_a.curve_at(65536).get("decode_tok_s"),
            cand_b.curve_at(65536).get("decode_tok_s"),
            True,
        ),
        (
            "Prefix Cache ×",
            (cand_a.speed.get("prefix_cache") or {}).get("speedup"),
            (cand_b.speed.get("prefix_cache") or {}).get("speedup"),
            True,
        ),
        (
            "Max C Agg tok/s",
            cand_a.max_concurrency_row().get("aggregate_tok_s"),
            cand_b.max_concurrency_row().get("aggregate_tok_s"),
            True,
        ),
        (
            "OCR Speed (inv s)",
            cand_a.ocr.get("mean_wall_s"),
            cand_b.ocr.get("mean_wall_s"),
            False,
        ),
        (
            "HASS TTFT (inv s)",
            cand_a.hass.get("mean_ttft_s"),
            cand_b.hass.get("mean_ttft_s"),
            False,
        ),
    ]
    labels: list[str] = []
    deltas: list[float] = []
    colors: list[str] = []
    for name, val_a, val_b, higher_is_better in metrics:
        if (
            not isinstance(val_a, (int, float))
            or not isinstance(val_b, (int, float))
            or val_a == 0
        ):
            continue
        pct = ((float(val_b) - float(val_a)) / abs(float(val_a))) * 100.0
        good = pct >= 0 if higher_is_better else pct <= 0
        labels.append(name)
        deltas.append(round(pct, 1))
        colors.append("#34d399" if good else "#fb7185")

    title = f"A/B Delta: {cand_b.label} vs {cand_a.label} (%)"
    if not labels:
        return _empty_figure(title, "No overlapping metrics for A/B delta")

    fig = go.Figure(
        data=go.Bar(
            x=labels, y=deltas, marker_color=colors, text=[f"{d:+.1f}%" for d in deltas]
        )
    )
    return _base_layout(fig, title=title, xaxis="Metric", yaxis="Delta (%)")


def build_harness_crossover_chart(records: list[HarnessBenchRecord]) -> go.Figure:
    """Plot mean wall time across Local / Cheap Cloud / Frontier tiers per harness ('Crutch vs. Cage')."""
    title = "Harness Wall-Time Crossover by Model Tier (Crutch vs. Cage)"
    tier_order = ("local", "cheap_cloud", "frontier")
    harness_points: dict[str, dict[str, list[float]]] = {}
    for rec in records:
        for h_name, stats in rec.by_harness.items():
            dur = stats.get("mean_duration_s")
            if isinstance(dur, (int, float)):
                harness_points.setdefault(h_name, {}).setdefault(rec.tier, []).append(
                    float(dur)
                )
    if not harness_points:
        return _empty_figure(title)

    fig = go.Figure()
    for idx, h_name in enumerate(sorted(harness_points)):
        tiers_present = [t for t in tier_order if t in harness_points[h_name]]
        vals = [
            round(sum(harness_points[h_name][t]) / len(harness_points[h_name][t]), 2)
            for t in tiers_present
        ]
        fig.add_trace(
            go.Bar(
                name=h_name,
                x=tiers_present,
                y=vals,
                marker_color=DARK_PALETTE[idx % len(DARK_PALETTE)],
            )
        )
    fig.update_layout(barmode="group")
    return _base_layout(
        fig, title=title, xaxis="Model Tier", yaxis="Mean Wall Time (s)"
    )


def build_harness_cache_cost_chart(records: list[HarnessBenchRecord]) -> go.Figure:
    """Plot harness cache hit ratio (%) vs reconciled USD cost."""
    title = "Harness Prompt Cache Reuse (%) vs Cost (USD)"
    points: list[tuple[str, float, float]] = []
    for rec in records:
        for h_name, stats in rec.by_harness.items():
            cache = stats.get("mean_cache_hit_ratio")
            cost = stats.get("total_cost_usd")
            if isinstance(cache, (int, float)) and isinstance(cost, (int, float)):
                points.append(
                    (
                        f"{h_name} · {rec.model}",
                        round(float(cache) * 100.0, 2),
                        float(cost),
                    )
                )
    if not points:
        return _empty_figure(title)

    fig = go.Figure(
        data=go.Scatter(
            x=[p[2] for p in points],
            y=[p[1] for p in points],
            mode="markers+text",
            text=[p[0] for p in points],
            textposition="top center",
            marker={"size": 12, "color": "#38bdf8"},
        )
    )
    return _base_layout(
        fig, title=title, xaxis="Reconciled Cost (USD)", yaxis="Cache Hit Ratio (%)"
    )


def build_pareto_hull_chart(dataset: dict[str, Any]) -> go.Figure:
    """Plot AA v5.1 real total index cost vs Intelligence Index with upper convex hull line."""
    title = "AA v5.1 Real-Cost Upper Convex Hull"
    models = dataset.get("models") or []
    hull = dataset.get("hull") or []
    if not models:
        return _empty_figure(title)

    dominated = [m for m in models if not m.get("on_hull")]
    fig = go.Figure()
    if dominated:
        fig.add_trace(
            go.Scatter(
                x=[m["index_total_cost_usd"] for m in dominated],
                y=[m["aaii_score"] for m in dominated],
                mode="markers+text",
                text=[m["model"] for m in dominated],
                textposition="bottom right",
                name="Dominated",
                marker={"size": 10, "color": "#64748b"},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[m["index_total_cost_usd"] for m in hull],
            y=[m["aaii_score"] for m in hull],
            mode="lines+markers+text",
            text=[m["model"] for m in hull],
            textposition="top center",
            name="Pareto Hull Winner",
            line={"color": "#34d399", "width": 3},
            marker={"size": 13, "color": "#34d399"},
        )
    )
    fig.update_xaxes(type="log")
    return _base_layout(
        fig,
        title=title,
        xaxis="AA Index Total Cost (USD, log)",
        yaxis="AAII v5.1 Score",
    )


def build_cache_penalty_chart(curve: list[dict[str, Any]]) -> go.Figure:
    """Plot Option 2B cache-penalty guard block rate vs penalty threshold."""
    title = "Option 2B Cache-Penalty Guard (Blocked Noisy Switches %)"
    if not curve:
        return _empty_figure(title)

    fig = go.Figure(
        data=go.Scatter(
            x=[r["penalty_limit"] for r in curve],
            y=[r["block_rate_pct"] for r in curve],
            mode="lines+markers",
            name="Blocked Cold Switches (%)",
            line={"color": "#f59e0b", "width": 3},
        )
    )
    fig.add_vline(
        x=5.0,
        line_dash="dash",
        line_color="#34d399",
        annotation_text="Live Option 2B (5.0)",
    )
    return _base_layout(
        fig, title=title, xaxis="Max Penalty Threshold", yaxis="Blocked Switches (%)"
    )


def build_ssim_cutoff_chart(
    sweep: list[dict[str, Any]], *, selected_cutoff: float | None = None
) -> go.Figure:
    """Plot ssim Turn-0 cutoff trade-off: Cost Savings (%) vs Reward Loss (pp)."""
    title = "Switchyard Turn-0 Cutoff Calibration (Savings vs Reward)"
    if not sweep:
        return _empty_figure(title)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[r["cutoff"] for r in sweep],
            y=[r["cost_savings_pct"] for r in sweep],
            mode="lines+markers",
            name="Cost Savings (%)",
            line={"color": "#34d399", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[r["cutoff"] for r in sweep],
            y=[round(r["reward_loss"] * 100.0, 2) for r in sweep],
            mode="lines+markers",
            name="Reward Loss (pp)",
            line={"color": "#fb7185", "width": 2.5},
        )
    )
    if selected_cutoff is not None:
        fig.add_vline(
            x=selected_cutoff,
            line_dash="dot",
            line_color="#38bdf8",
            annotation_text=f"Selected {selected_cutoff:.2f}",
        )
    return _base_layout(
        fig, title=title, xaxis="Turn-0 Decision Cutoff", yaxis="Percent / pp"
    )


def build_spend_breakdown_chart(spend_summary: dict[str, Any]) -> go.Figure:
    """Plot LiteLLM_SpendLogs call volume and USD spend by model group."""
    title = "LiteLLM_SpendLogs Calls & Spend by Model Group"
    groups = spend_summary.get("by_model_group") or []
    if not groups:
        return _empty_figure(title)

    fig = go.Figure(
        data=go.Bar(
            x=[g["model_group"] for g in groups],
            y=[g["calls"] for g in groups],
            text=[f"${g['usd']:.4f}" for g in groups],
            marker_color="#38bdf8",
        )
    )
    return _base_layout(fig, title=title, xaxis="Model Group", yaxis="Calls")
