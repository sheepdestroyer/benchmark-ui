"""Tab 3: LLM-Routing & Switchyard Efficiency Lab."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.charts import (
    build_cache_penalty_chart,
    build_pareto_hull_chart,
    build_spend_breakdown_chart,
    build_ssim_cutoff_chart,
)
from core.routing_analytics import (
    aggregate_spend_logs,
    extract_cache_penalty_curve,
    parse_aaii_pareto_dataset,
    simulate_ssim_cutoff,
    sweep_ssim_cutoffs,
)
from core.storage import ArtifactRegistry
from ui.styles import badge_html


def _render_live_switchyard(
    live_stats: dict[str, Any], live_switchyard: dict[str, Any]
) -> None:
    st.markdown("### Live Switchyard & Pool Telemetry (`LLM-Routing`)")
    if not live_stats.get("available"):
        st.warning(
            f"Live `LLM-Routing` API unreachable ({live_stats.get('error')}); "
            "showing offline snapshot analytics below."
        )
        return

    data = live_stats["data"]
    raw_sw = data.get("switchyard")
    sw: dict[str, Any] = raw_sw if isinstance(raw_sw, dict) else {}
    raw_spend = data.get("openrouter_spend")
    spend: dict[str, Any] = raw_spend if isinstance(raw_spend, dict) else {}
    raw_ultra = data.get("google_ultra_quota")
    ultra: dict[str, Any] = raw_ultra if isinstance(raw_ultra, dict) else {}
    raw_sw_cfg = live_switchyard.get("data") if live_switchyard.get("available") else {}
    sw_cfg: dict[str, Any] = raw_sw_cfg if isinstance(raw_sw_cfg, dict) else {}

    cutoff = sw_cfg.get(
        "auto_base_threshold", data.get("switchyard_auto_base_threshold")
    )
    penalty = sw_cfg.get(
        "cache_aware_max_penalty", data.get("switchyard_cache_aware_max_penalty")
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Switchyard Decisions",
        int(sw.get("total") or 0),
        f"{sw.get('local_pct', 0)}% local",
    )
    m2.metric("Turn-0 Cutoff", f"{cutoff}" if cutoff is not None else "-")
    m3.metric("Option 2B Max Penalty", f"{penalty}" if penalty is not None else "-")
    m4.metric(
        "OpenRouter Monthly",
        f"${float(spend.get('monthly_usd') or 0.0):.2f}",
        f"/ ${float(spend.get('monthly_budget_usd') or 0.0):.0f} cap",
    )
    m5.metric(
        "Google AI Ultra Quota",
        f"{ultra.get('used_pct', '-')}%" if ultra.get("available") else "-",
        f"+{ultra.get('delta_24h_pct', 0)}% / 24h" if ultra.get("available") else None,
    )

    routes = sw.get("routes") if isinstance(sw.get("routes"), list) else []
    if routes:
        st.dataframe(pd.DataFrame(routes), hide_index=True, width="stretch")


def _render_langfuse_and_raven(
    registry: ArtifactRegistry, live_langfuse: dict[str, Any]
) -> None:
    st.markdown("### Langfuse Scorecard & Raven-1 / Hindsight Rubrics")
    snap = registry.latest_routing("scorecard")
    source = (
        live_langfuse
        if live_langfuse.get("available")
        else (snap.payload if snap and snap.payload.get("available") else None)
    )
    if not source:
        st.info(
            "Langfuse read-only scorecard not configured yet (set `LANGFUSE_READ_*` in "
            "`langfuse-read.env` or run `scripts/sync_routing_snapshot.py`)."
        )
        return

    origin = (
        "Live Langfuse API"
        if source is live_langfuse
        else f"Snapshot ({snap.timestamp[:19] if snap else ''})"
    )
    st.caption(f"Source: **{origin}** · Window: `{source.get('window_hours', 24)}h`")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Generations", int(source.get("observations_count") or 0))
    k2.metric("Local Offload", f"{source.get('local_offload_pct', 0.0)}%")
    k3.metric("Prompt Cache Hit", f"{source.get('cache_hit_pct', 0.0)}%")
    k4.metric("Reconciled Cost", f"${float(source.get('total_cost_usd') or 0.0):.4f}")

    raw_rubrics = source.get("rubrics")
    rubrics: dict[str, Any] = raw_rubrics if isinstance(raw_rubrics, dict) else {}
    raw_numeric = rubrics.get("numeric")
    numeric: dict[str, Any] = raw_numeric if isinstance(raw_numeric, dict) else {}
    raw_categorical = rubrics.get("categorical")
    categorical: dict[str, Any] = (
        raw_categorical if isinstance(raw_categorical, dict) else {}
    )

    r1, r2 = st.columns(2)
    with r1:
        num_rows = [
            {"Rubric": k, "Mean (/5)": v.get("mean"), "Count": v.get("count")}
            for k, v in numeric.items()
            if isinstance(v, dict)
        ]
        if num_rows:
            st.dataframe(pd.DataFrame(num_rows), hide_index=True, width="stretch")
    with r2:
        cat_rows = [
            {
                "Rubric": k,
                "Distribution": ", ".join(
                    f"{lbl}: {cnt}" for lbl, cnt in sorted(v.items())
                )
                or "—",
            }
            for k, v in categorical.items()
            if isinstance(v, dict)
        ]
        if cat_rows:
            st.dataframe(pd.DataFrame(cat_rows), hide_index=True, width="stretch")


def render(
    registry: ArtifactRegistry,
    live_stats: dict[str, Any],
    live_switchyard: dict[str, Any],
    live_langfuse: dict[str, Any],
) -> None:
    """Render Tab 3: LLM-Routing & Switchyard Efficiency Lab."""
    _render_live_switchyard(live_stats, live_switchyard)
    st.divider()
    _render_langfuse_and_raven(registry, live_langfuse)
    st.divider()

    # Option 2B Cache-Penalty Curve & Interactive ssim Cutoff Simulator
    st.markdown(
        "### Option 2B Cache-Penalty Guard & Interactive `ssim` Turn-0 Cutoff Simulator"
    )
    c1, c2 = st.columns(2)
    with c1:
        cache_snap = registry.latest_routing("cache_sweep")
        curve = extract_cache_penalty_curve(cache_snap.payload) if cache_snap else []
        st.plotly_chart(build_cache_penalty_chart(curve), theme=None, width="stretch")

    with c2:
        ssim_snap = registry.latest_routing("ssim_cutoff")
        tasks = ssim_snap.payload.get("tasks", []) if ssim_snap else []
        cutoff = st.slider(
            "Interactive Turn-0 Decision Cutoff (`capable_score` threshold)",
            min_value=0.50,
            max_value=0.95,
            value=0.75,
            step=0.05,
            key="tab3_ssim_cutoff",
        )
        sweep = sweep_ssim_cutoffs(tasks)
        sim = simulate_ssim_cutoff(tasks, cutoff)
        st.plotly_chart(
            build_ssim_cutoff_chart(sweep, selected_cutoff=cutoff),
            theme=None,
            width="stretch",
        )
        if sim["tasks_total"] > 0:
            s1, s2, s3 = st.columns(3)
            s1.metric("Local Offload", f"{sim['local_offload_pct']}%")
            s2.metric("Turn-0 Savings", f"{sim['cost_savings_pct']}%")
            s3.metric("Reward Loss", f"{sim['reward_loss'] * 100:.1f} pp")
            with st.expander("Per-task routing breakdown at selected cutoff"):
                st.dataframe(
                    pd.DataFrame(sim["breakdown"]), hide_index=True, width="stretch"
                )

    st.divider()

    # AA v5.1 Pareto Hull & LiteLLM_SpendLogs Zero-Leak Audit
    st.markdown("### AA v5.1 Real-Cost Pareto Frontier & `LiteLLM_SpendLogs` Audit")
    p1, p2 = st.columns(2)
    with p1:
        pareto_snap = registry.latest_routing("pareto_frontier")
        pareto_ds = (
            parse_aaii_pareto_dataset(pareto_snap.payload)
            if pareto_snap
            else {"models": [], "hull": []}
        )
        st.plotly_chart(build_pareto_hull_chart(pareto_ds), theme=None, width="stretch")
        if pareto_ds["models"]:
            st.dataframe(
                pd.DataFrame(pareto_ds["models"]), hide_index=True, width="stretch"
            )

    with p2:
        spend_snap = registry.latest_routing("spend_logs")
        raw_spend_sum = spend_snap.payload.get("summary") if spend_snap else None
        spend_summary: dict[str, Any] = (
            raw_spend_sum
            if isinstance(raw_spend_sum, dict)
            else aggregate_spend_logs(
                spend_snap.payload.get("rows", []) if spend_snap else []
            )
        )
        if spend_summary.get("zero_leak_verified", True):
            st.markdown(
                badge_html("ZERO X-Lan-Only Cloud Leaks Verified", "ok"),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                badge_html(
                    f"ALERT: {spend_summary['lan_only_cloud_leaks']} X-Lan-Only Cloud Leak(s)",
                    "fail",
                ),
                unsafe_allow_html=True,
            )
        st.plotly_chart(
            build_spend_breakdown_chart(spend_summary), theme=None, width="stretch"
        )
        if spend_summary.get("by_model_group"):
            st.dataframe(
                pd.DataFrame(spend_summary["by_model_group"]),
                hide_index=True,
                width="stretch",
            )
