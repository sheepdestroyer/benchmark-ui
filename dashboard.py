"""Thin Streamlit entrypoint for Homelab LLM Benchmark UI v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from core import BENCHMARK_UI_VERSION
from core.routing_client import (
    fetch_dashboard_stats,
    fetch_langfuse_summary,
    fetch_switchyard_config,
)
from core.storage import (
    ArtifactRegistry,
    StorageRoots,
    resolve_storage_roots,
    scan_artifacts,
)
from ui import styles, tab_harnesses, tab_models, tab_routing, tab_runner_history


@st.cache_data(ttl=30)
def _cached_registry(history_dir: str, snapshots_dir: str) -> ArtifactRegistry:
    return scan_artifacts(
        StorageRoots(history_dir=Path(history_dir), snapshots_dir=Path(snapshots_dir))
    )


@st.cache_data(ttl=15)
def _cached_live_stats() -> dict[str, Any]:
    return fetch_dashboard_stats()


@st.cache_data(ttl=15)
def _cached_switchyard_cfg() -> dict[str, Any]:
    return fetch_switchyard_config()


@st.cache_data(ttl=60)
def _cached_langfuse() -> dict[str, Any]:
    return fetch_langfuse_summary(hours=24)


def main() -> None:
    """Render the 4-tab Benchmark UI v2 application."""
    st.set_page_config(
        page_title=f"Homelab LLM Benchmark UI v{BENCHMARK_UI_VERSION}",
        page_icon="📊",
        layout="wide",
    )
    styles.inject_styles()

    roots = resolve_storage_roots()
    with st.sidebar:
        st.title(f"Benchmark UI `v{BENCHMARK_UI_VERSION}`")
        st.caption(
            f"History: `{roots.history_dir}`\nSnapshots: `{roots.snapshots_dir}`"
        )
        if st.button("Refresh Data", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    registry = _cached_registry(str(roots.history_dir), str(roots.snapshots_dir))
    live_stats = _cached_live_stats()
    live_switchyard = _cached_switchyard_cfg()
    live_langfuse = _cached_langfuse()

    tabs = st.tabs(
        [
            "Local Model & Engine Matrix",
            "Harness Lab",
            "LLM-Routing & Switchyard Lab",
            "Run & Compare / History",
        ]
    )
    with tabs[0]:
        tab_models.render(registry, live_stats)
    with tabs[1]:
        tab_harnesses.render(registry)
    with tabs[2]:
        tab_routing.render(registry, live_stats, live_switchyard, live_langfuse)
    with tabs[3]:
        tab_runner_history.render(registry, roots)


if __name__ == "__main__":
    main()
