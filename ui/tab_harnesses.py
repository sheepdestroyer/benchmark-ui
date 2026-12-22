"""Tab 2: Harness Lab (Pi, Hermes, Goose, FreeHand, OpenCode crossover & failure inspector)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.charts import build_harness_cache_cost_chart, build_harness_crossover_chart
from core.storage import ArtifactRegistry


def render(registry: ArtifactRegistry) -> None:
    """Render Tab 2: Multi-Harness Coding Lab."""
    st.subheader(
        "Agentic Coding Harness Lab (`Pi` · `Hermes` · `Goose` · `FreeHand` · `OpenCode`)"
    )
    records = registry.harnesses
    if not records:
        st.info(
            "No harness benchmark artifacts found. Run `homelab_harness_bench.py` on the host "
            "or drop a `results.json` file in **Run & Compare / History**."
        )
        return

    tiers = ["all", "local", "cheap_cloud", "frontier"]
    tier_filter = st.radio(
        "Filter by Model Tier", options=tiers, horizontal=True, key="tab2_tier"
    )
    filtered = (
        records
        if tier_filter == "all"
        else [r for r in records if r.tier == tier_filter]
    )
    if not filtered:
        st.warning(f"No harness runs recorded for tier `{tier_filter}`.")
        return

    # KPI summary strip
    all_rows: list[dict[str, Any]] = []
    for rec in filtered:
        for h_name, stats in rec.by_harness.items():
            all_rows.append(
                {
                    "Tier": rec.tier,
                    "Model": rec.model,
                    "Harness": h_name,
                    "Passed": f"{stats.get('passed', 0)}/{stats.get('runs', 0)}",
                    "pass@1": round(float(stats.get("pass_at_1") or 0.0) * 100.0, 1),
                    "Mean Wall (s)": round(
                        float(stats.get("mean_duration_s") or 0.0), 2
                    ),
                    "Cache Hit (%)": round(
                        float(stats.get("mean_cache_hit_ratio") or 0.0) * 100.0, 2
                    ),
                    "Mean Tokens": round(
                        float(stats.get("mean_total_tokens") or 0.0), 0
                    ),
                    "Cost (USD)": round(float(stats.get("total_cost_usd") or 0.0), 4),
                    "Timestamp": rec.timestamp[:19],
                }
            )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Harness Runs Loaded", len(all_rows))
    k2.metric("Distinct Harnesses", len({r["Harness"] for r in all_rows}))
    best_wall = min(
        (r["Mean Wall (s)"] for r in all_rows if r["Mean Wall (s)"] > 0), default=0.0
    )
    k3.metric("Fastest Mean Wall", f"{best_wall:.2f}s")
    total_usd = sum(float(r["Cost (USD)"]) for r in all_rows)
    k4.metric("Total Bench Spend", f"${total_usd:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_harness_crossover_chart(filtered), theme=None, width="stretch"
        )
    with c2:
        st.plotly_chart(
            build_harness_cache_cost_chart(filtered), theme=None, width="stretch"
        )

    st.markdown("### Harness Leaderboard")
    st.dataframe(
        pd.DataFrame(all_rows).sort_values(by=["Tier", "Mean Wall (s)"]),
        hide_index=True,
        width="stretch",
    )

    # Per-task execution & failure inspector
    st.markdown("### Per-Task Run & Failure Inspector")
    only_failed = st.checkbox(
        "Show failing / error runs only", value=False, key="tab2_only_fail"
    )
    run_rows: list[dict[str, Any]] = []
    for rec in filtered:
        for run in rec.runs:
            passed = bool(run.get("passed"))
            if only_failed and passed:
                continue
            run_rows.append(
                {
                    "Tier": rec.tier,
                    "Model": str(run.get("model") or rec.model),
                    "Harness": str(
                        run.get("harness")
                        or (rec.harnesses[0] if rec.harnesses else "")
                    ),
                    "Task": str(run.get("task") or ""),
                    "Repeat": run.get("repeat"),
                    "Passed": "✅" if passed else "❌",
                    "Status": str(run.get("harness_status") or ""),
                    "Wall (s)": run.get("duration_s"),
                    "Turns": run.get("turns") or run.get("goose_turns"),
                    "Error": str(run.get("error") or ""),
                    "Grade Output": str(run.get("grade_output") or "")[:240],
                }
            )

    if run_rows:
        st.dataframe(pd.DataFrame(run_rows), hide_index=True, width="stretch")
    else:
        st.success("Zero failing runs in the selected tier filter.")
