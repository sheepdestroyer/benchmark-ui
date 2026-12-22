"""Tab 4: Run & Compare / History (in-container runner, CLI recipes, JSON dropzone, legacy archive)."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from core.endpoints import (
    delete_endpoint,
    load_endpoints,
    probe_endpoint_models,
    upsert_endpoint,
)
from core.runner import (
    EvalRunConfig,
    cancel_process,
    enqueue_stream,
    generate_cli_recipes,
    launch_eval_process,
)
from core.storage import ArtifactRegistry, StorageRoots, import_json_artifact
from eval_candidate import PROFILES


def _render_endpoint_manager(ep_file: Path) -> list[dict[str, str]]:
    endpoints = load_endpoints(ep_file)
    with st.expander("Manage Saved Endpoints (`endpoints.json`, 0600, SSRF-guarded)"):
        names = [e["name"] for e in endpoints]
        choice = st.selectbox(
            "Edit existing or create new",
            options=["+ New Endpoint", *names],
            key="ep_mgr_sel",
        )
        current = next(
            (e for e in endpoints if e["name"] == choice),
            {"name": "", "url": "https://", "api_key": ""},
        )
        c1, c2 = st.columns(2)
        ep_name = c1.text_input("Name", value=current["name"], key=f"ep_name_{choice}")
        ep_url = c2.text_input(
            "Base URL (HTTPS LAN preferred)",
            value=current["url"],
            key=f"ep_url_{choice}",
        )
        ep_key = st.text_input(
            "Optional Bearer API Key",
            value=current["api_key"],
            type="password",
            key=f"ep_key_{choice}",
        )

        b1, b2 = st.columns(2)
        if b1.button("Save Endpoint", type="primary", key="ep_save_btn"):
            try:
                endpoints = upsert_endpoint(ep_file, ep_name, ep_url, ep_key)
                st.success(f"Saved endpoint `{ep_name}`.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        if choice != "+ New Endpoint" and b2.button(
            "Delete Endpoint", key="ep_del_btn"
        ):
            endpoints = delete_endpoint(ep_file, choice)
            st.warning(f"Deleted endpoint `{choice}`.")
            st.rerun()
    return endpoints


def _render_in_container_runner(roots: StorageRoots) -> None:
    st.markdown("### In-Container 5-Dimension Evaluator (`eval_candidate.py`)")
    ep_file = roots.history_dir / "endpoints.json"
    endpoints = _render_endpoint_manager(ep_file)
    ep_map = {e["name"]: e for e in endpoints}

    c1, c2, c3 = st.columns(3)
    ep_name = c1.selectbox("Target Endpoint", options=list(ep_map), key="runner_ep_sel")
    selected_ep = ep_map[ep_name]

    if c2.button("Probe `/v1/models`", key="runner_probe_btn"):
        st.session_state["probe_result"] = probe_endpoint_models(
            selected_ep["url"], selected_ep.get("api_key") or None
        )
    probe = st.session_state.get("probe_result")
    probed_models = (
        probe.get("models", [])
        if isinstance(probe, dict) and probe.get("online")
        else []
    )
    if isinstance(probe, dict):
        if probe.get("online"):
            c2.caption(f"Online · {len(probed_models)} model(s)")
        else:
            c2.caption(f"Probe failed: {probe.get('error')}")

    default_model = probed_models[0] if probed_models else ep_name
    selected_model = (
        c3.selectbox("Model", options=probed_models, key="runner_model_sel")
        if probed_models
        else c3.text_input("Model Alias", value=default_model, key="runner_model_txt")
    )
    model = str(selected_model or default_model)

    r1, r2, r3, r4 = st.columns(4)
    label = r1.text_input(
        "Candidate Label",
        value=f"{ep_name}-{time.strftime('%Y%m%d-%H%M')}",
        key="runner_label",
    )
    profile = r2.selectbox(
        "Sampling Profile", options=sorted(PROFILES), index=0, key="runner_profile"
    )
    max_parallel = int(
        r3.number_input(
            "Max Parallel Slots", min_value=1, max_value=16, value=8, key="runner_par"
        )
    )
    contexts_str = r4.text_input(
        "Context Lengths", value="4096,16384,65536", key="runner_ctx"
    )

    f1, f2 = st.columns(2)
    skip_vision = f1.checkbox(
        "Skip Vision OCR (6 pages)", value=False, key="runner_skip_vis"
    )
    skip_mrcr = f2.checkbox(
        "Skip Long-Context MRCR (32K–180K)", value=False, key="runner_skip_mrcr"
    )

    active_proc = st.session_state.get("eval_proc")
    running = active_proc is not None and active_proc.poll() is None

    act1, act2 = st.columns(2)
    if act1.button(
        "Launch 5-Dimension Eval",
        type="primary",
        disabled=running,
        key="runner_start_btn",
    ):
        try:
            ctx_vals = tuple(
                int(x.strip()) for x in contexts_str.split(",") if x.strip()
            )
            out_path = (
                roots.history_dir / "evals" / f"{label.strip().replace(' ', '_')}.json"
            )
            cfg = EvalRunConfig(
                label=label,
                endpoint=selected_ep["url"],
                model=model,
                profile=profile,
                output_path=out_path,
                max_parallel=max_parallel,
                contexts=ctx_vals,
                skip_vision=skip_vision,
                skip_mrcr=skip_mrcr,
                fixtures_dir=Path("/tmp/eval_fixtures"),
                save_to_history_dir=None,
                api_key=selected_ep.get("api_key") or None,
            )
            proc, display_cmd = launch_eval_process(cfg)
            log_q: queue.Queue[str] = queue.Queue()
            if proc.stdout is not None:
                t = threading.Thread(
                    target=enqueue_stream, args=(proc.stdout, log_q), daemon=True
                )
                t.start()
            st.session_state["eval_proc"] = proc
            st.session_state["eval_queue"] = log_q
            st.session_state["eval_logs"] = [f"$ {' '.join(display_cmd)}\n"]
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    if (
        running
        and active_proc is not None
        and act2.button("Cancel Running Eval", key="runner_cancel_btn")
    ):
        cancel_process(active_proc)
        st.session_state["eval_logs"].append("\n[Cancelled by user]\n")
        st.rerun()

    if "eval_logs" in st.session_state:
        drain_q = st.session_state.get("eval_queue")
        if isinstance(drain_q, queue.Queue):
            while not drain_q.empty():
                st.session_state["eval_logs"].append(drain_q.get_nowait())
        if active_proc is not None and active_proc.poll() is not None:
            st.info(
                f"Evaluation exited with code `{active_proc.returncode}`. Click **Refresh Data** in sidebar."
            )
        st.code("".join(st.session_state["eval_logs"])[-8000:], language="text")


def render(registry: ArtifactRegistry, roots: StorageRoots) -> None:
    """Render Tab 4: Runner, CLI Recipes, JSON Dropzone, Registry Export & Legacy Archive."""
    _render_in_container_runner(roots)
    st.divider()

    # Host CLI Recipes + Drag-and-Drop Importer
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("### Host CLI Recipes")
        recipes = generate_cli_recipes()
        chosen_recipe = st.selectbox(
            "Recipe", options=list(recipes), key="tab4_recipe_sel"
        )
        st.code(recipes[chosen_recipe], language="bash")

    with c2:
        st.markdown("### Drag-and-Drop JSON Artifact Import")
        uploaded = st.file_uploader(
            "Import `eval_candidate`, `homelab_harness_bench`, `spillover_bench`, `ssim`, or `aaii` JSON",
            type=["json"],
            key="tab4_uploader",
        )
        if uploaded is not None and st.button(
            "Validate & Save Artifact", type="primary", key="tab4_import_btn"
        ):
            try:
                kind, dest = import_json_artifact(
                    uploaded.getvalue(), uploaded.name, roots
                )
                st.success(f"Imported `{kind}` artifact to `{dest.name}`.")
                st.cache_data.clear()
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    st.divider()

    # Unified v2 Artifact Registry & Export
    st.markdown("### Unified Artifact Registry & Export")
    reg_rows: list[dict[str, Any]] = []
    for ev in registry.evals:
        reg_rows.append(
            {
                "Kind": "eval",
                "Tier": ev.source_tier,
                "Label": ev.label,
                "Model": ev.model,
                "Schema": ev.schema_version,
                "Timestamp": ev.timestamp[:19],
                "File": Path(ev.source_path).name if ev.source_path else "",
            }
        )
    for hr in registry.harnesses:
        reg_rows.append(
            {
                "Kind": "harness",
                "Tier": hr.source_tier,
                "Label": hr.label,
                "Model": hr.model,
                "Schema": hr.schema_version,
                "Timestamp": hr.timestamp[:19],
                "File": Path(hr.source_path).name if hr.source_path else "",
            }
        )
    for rt in registry.routing:
        reg_rows.append(
            {
                "Kind": f"routing:{rt.kind}",
                "Tier": rt.source_tier,
                "Label": rt.label,
                "Model": "switchyard",
                "Schema": rt.schema_version,
                "Timestamp": rt.timestamp[:19],
                "File": Path(rt.source_path).name if rt.source_path else "",
            }
        )

    if reg_rows:
        df = pd.DataFrame(reg_rows)
        st.dataframe(df, hide_index=True, width="stretch")
        e1, e2 = st.columns(2)
        e1.download_button(
            "Download Registry CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="benchmark_registry_v2.csv",
            mime="text/csv",
        )
        e2.download_button(
            "Download Registry JSON",
            data=json.dumps(reg_rows, indent=2).encode("utf-8"),
            file_name="benchmark_registry_v2.json",
            mime="application/json",
        )
    else:
        st.info("No v2 artifacts in `history/` or `snapshots/` yet.")

    if registry.warnings:
        with st.expander(f"Registry Load Warnings ({len(registry.warnings)})"):
            for w in registry.warnings:
                st.caption(w)

    # Collapsible Read-Only Legacy Archive
    with st.expander(
        f"Legacy Archive (Read-Only `run_*.json`, {len(registry.legacy)} files)"
    ):
        if registry.legacy:
            leg_rows = [
                {
                    "Timestamp": r.timestamp[:19],
                    "Model": r.model_name,
                    "Base Quant": r.base_quant,
                    "KV Quant": r.kv_quant,
                    "Prefill (tok/s)": r.prefill_tok_s,
                    "Decode (tok/s)": r.decode_tok_s,
                    "TTFT (s)": r.ttft_s,
                    "File": r.filename,
                }
                for r in registry.legacy
            ]
            st.dataframe(pd.DataFrame(leg_rows), hide_index=True, width="stretch")
        else:
            st.caption("No legacy `run_*.json` files present.")
