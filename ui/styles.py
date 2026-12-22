"""Dark-mode telemetry CSS and small HTML badge helpers for Benchmark UI v2."""

from __future__ import annotations

import html

import streamlit as st

CUSTOM_CSS = """
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1480px; }
  .bui-banner {
    background: linear-gradient(135deg, rgba(15,23,42,0.92), rgba(30,41,59,0.82));
    border: 1px solid rgba(148,163,184,0.22);
    border-radius: 12px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.9rem;
  }
  .bui-card {
    background: rgba(15,23,42,0.72);
    border: 1px solid rgba(148,163,184,0.18);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.65rem;
  }
  .bui-pill {
    display: inline-block;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-right: 0.35rem;
  }
  .bui-pill-ok { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(52,211,153,0.4); }
  .bui-pill-fail { background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(251,113,133,0.4); }
  .bui-pill-warn { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(251,191,36,0.4); }
  .bui-pill-info { background: rgba(56,189,248,0.16); color: #38bdf8; border: 1px solid rgba(56,189,248,0.4); }
  .bui-muted { color: #94a3b8; font-size: 0.86rem; }
</style>
"""


def inject_styles() -> None:
    """Inject Benchmark UI v2 dark telemetry stylesheet."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def badge_html(label: str, variant: str = "info") -> str:
    """Render an escaped inline HTML status pill."""
    cls = {
        "ok": "bui-pill-ok",
        "fail": "bui-pill-fail",
        "warn": "bui-pill-warn",
        "info": "bui-pill-info",
    }.get(variant, "bui-pill-info")
    return f'<span class="bui-pill {cls}">{html.escape(label)}</span>'
