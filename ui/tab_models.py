"""Tab 1: Local Model & Engine Matrix (5-dimension evals, promotion gates, spillover)."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from core.charts import (
    build_ab_delta_chart,
    build_concurrency_scaling_chart,
    build_mrcr_bar_chart,
    build_ocr_heatmap_chart,
    build_prefill_decode_chart,
    build_spillover_sweep_chart,
)
from core.gates import evaluate_promotion_gates
from core.routing_analytics import summarize_spillover_sweep
from core.storage import ArtifactRegistry
from ui.styles import badge_html


def _render_live_pool_banner(live_stats: dict[str, Any]) -> None:
    data = live_stats.get("data") if live_stats.get("available") else {}
    local_pool = data.get("local_pool") if isinstance(data, dict) else {}
    hosts = local_pool.get("hosts") if isinstance(local_pool, dict) else []
    backend_health = data.get("backend_health") if isinstance(data, dict) else {}

    if not hosts:
        err = live_stats.get("error") or "Live LLM-Routing telemetry unavailable"
        st.markdown(
            f'<div class="bui-banner">{badge_html("Offline / Snapshot Mode", "warn")}'
            f'<span class="bui-muted">{html.escape(str(err))}</span></div>',
            unsafe_allow_html=True,
        )
        return

    cols = st.columns(len(hosts))
    for col, host in zip(cols, hosts):
        name = str(host.get("host") or "host")
        model_label = str(
            host.get("loaded_model")
            or host.get("model_name")
            or host.get("model")
            or f"{name}-llm"
        )
        detail = str(host.get("detail") or "")
        online = bool(host.get("online"))
        loaded = host.get("loaded")
        if online and loaded is False:
            pill = badge_html("Unloaded · GPU Lease", "warn")
        elif online:
            pill = badge_html("Online", "ok")
        else:
            pill = badge_html("Offline", "fail")

        inflight = int(host.get("inflight") or 0)
        max_slots = int(host.get("max_slots") or 0)
        port = str(host.get("port") or "")
        bh = (
            backend_health.get(f"{name}_llm")
            if isinstance(backend_health, dict)
            else {}
        )
        ctx_detail = str(bh.get("detail") or detail) if isinstance(bh, dict) else detail

        with col:
            st.markdown(
                f'<div class="bui-card">'
                f"<div><strong>{html.escape(name.upper())}</strong> {pill} "
                f"{badge_html(f'Slots {inflight}/{max_slots}', 'info')}</div>"
                f"<div style='margin-top:0.35rem'><code>{html.escape(model_label)}</code></div>"
                f'<div class="bui-muted" style="margin-top:0.2rem">'
                f"{html.escape(ctx_detail)} · {html.escape(port)}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )


def render(registry: ArtifactRegistry, live_stats: dict[str, Any]) -> None:
    """Render Tab 1: Local Model & Engine Matrix."""
    st.subheader("Live Local Pool Telemetry (`x570-llm` + `gx10-llm`)")
    _render_live_pool_banner(live_stats)

    evals = registry.evals
    if not evals:
        st.info(
            "No 5-dimension evaluation artifacts found yet. Launch an eval in "
            "**Run & Compare / History** or import an `eval_candidate.py` JSON."
        )
        return

    labels = [r.label for r in evals]
    default_sel = labels[: min(6, len(labels))]
    selected_labels = st.multiselect(
        "Candidates to compare",
        options=labels,
        default=default_sel,
        key="tab1_candidates",
    )
    selected = [r for r in evals if r.label in selected_labels] or evals[:1]

    # 1. Hard Promotion Gate Scorecard
    st.markdown("### Promotion Gate Scorecard (`llm-stack-evaluation.md` §1)")
    gate_rows: list[dict[str, Any]] = []
    for rec in selected:
        rep = evaluate_promotion_gates(rec)
        row: dict[str, Any] = {
            "Candidate": rec.label,
            "Verdict": "PASS" if rep.overall_passed else "FAIL",
            "Gates": f"{rep.passed_count}/{rep.passed_count + rep.failed_count}",
        }
        for chk in rep.checks:
            icon = (
                "✅" if chk.passed is True else ("❌" if chk.passed is False else "⏭️")
            )
            row[chk.name] = f"{icon} {chk.actual}"
        gate_rows.append(row)
    st.dataframe(pd.DataFrame(gate_rows), hide_index=True, width="stretch")

    # 2. Prefill / Decode & Prefix Cache
    st.markdown("### Prefill / Decode Scaling & Prefix-Cache Reuse")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_prefill_decode_chart(selected, metric="decode_tok_s"),
            theme=None,
            width="stretch",
        )
    with c2:
        st.plotly_chart(
            build_prefill_decode_chart(selected, metric="prefill_tok_s"),
            theme=None,
            width="stretch",
        )

    cache_rows = []
    for rec in selected:
        pc = rec.speed.get("prefix_cache") if isinstance(rec.speed, dict) else {}
        c4k = rec.curve_at(4096)
        c64k = rec.curve_at(65536)
        cache_rows.append(
            {
                "Candidate": rec.label,
                "4K PF/Dec (tok/s)": f"{c4k.get('prefill_tok_s', '-')} / {c4k.get('decode_tok_s', '-')}",
                "64K PF/Dec (tok/s)": f"{c64k.get('prefill_tok_s', '-')} / {c64k.get('decode_tok_s', '-')}",
                "Cold TTFT (s)": pc.get("cold_ttft_s")
                if isinstance(pc, dict)
                else None,
                "Warm TTFT (s)": pc.get("warm_ttft_s")
                if isinstance(pc, dict)
                else None,
                "Cache Speedup (×)": pc.get("speedup")
                if isinstance(pc, dict)
                else None,
            }
        )
    st.dataframe(pd.DataFrame(cache_rows), hide_index=True, width="stretch")

    # 3. Concurrency C=1..8 + Spillover Sweep
    st.markdown("### Host Concurrency (`C=1..8`) & Pool Spillover Sweep")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.plotly_chart(
            build_concurrency_scaling_chart(selected),
            theme=None,
            width="stretch",
        )
    with sc2:
        spill_snap = registry.latest_routing("spillover_sweep")
        spill_summary = (
            summarize_spillover_sweep(spill_snap.payload)
            if spill_snap
            else {"rows": []}
        )
        st.plotly_chart(
            build_spillover_sweep_chart(spill_summary.get("rows", [])),
            theme=None,
            width="stretch",
        )
        if spill_summary.get("by_threshold"):
            st.caption(
                f"Spillover mode: `{spill_summary['mode']}` · Recommended threshold: "
                f"`{spill_summary['recommended_threshold']}`"
            )
            st.dataframe(
                pd.DataFrame(spill_summary["by_threshold"]),
                hide_index=True,
                width="stretch",
            )

    # 4. DIVORCE-IA OCR Heatmap & MRCR Long-Context Recall
    st.markdown("### DIVORCE-IA Vision OCR (FR+JA) & Long-Context MRCR")
    v1, v2 = st.columns(2)
    with v1:
        st.plotly_chart(build_ocr_heatmap_chart(selected), theme=None, width="stretch")
    with v2:
        st.plotly_chart(build_mrcr_bar_chart(selected), theme=None, width="stretch")

    # 5. Tools / Coding / HASS Matrix
    st.markdown("### Tools, Coding & Home Assistant Assist")
    cap_rows = []
    for rec in selected:
        cap_rows.append(
            {
                "Candidate": rec.label,
                "Profile": rec.profile,
                "Hermes Tools": f"{rec.hermes_tools.get('passed', '-')}/{rec.hermes_tools.get('total', '-')}",
                "Malformed / Leaks": f"{rec.hermes_tools.get('malformed', '-')} / {rec.hermes_tools.get('raw_leaks', '-')}",
                "Coding (pytest)": f"{rec.coding.get('passed', '-')}/{rec.coding.get('total', '-')}",
                "HASS": f"{rec.hass.get('passed', '-')}/{rec.hass.get('total', '-')}",
                "HASS Mean TTFT (s)": rec.hass.get("mean_ttft_s"),
                "OCR CER": rec.ocr.get("cer_mean"),
                "OCR Wall (s/p)": rec.ocr.get("mean_wall_s"),
            }
        )
    st.dataframe(pd.DataFrame(cap_rows), hide_index=True, width="stretch")

    # 6. Candidate A/B Delta
    if len(evals) >= 2:
        st.markdown("### Candidate A/B Delta")
        ab1, ab2 = st.columns(2)
        with ab1:
            base_label = st.selectbox(
                "Baseline (A)",
                options=labels,
                index=min(1, len(labels) - 1),
                key="tab1_ab_a",
            )
        with ab2:
            chal_label = st.selectbox(
                "Challenger (B)", options=labels, index=0, key="tab1_ab_b"
            )
        cand_a = next(r for r in evals if r.label == base_label)
        cand_b = next(r for r in evals if r.label == chal_label)
        st.plotly_chart(
            build_ab_delta_chart(cand_a, cand_b), theme=None, width="stretch"
        )
