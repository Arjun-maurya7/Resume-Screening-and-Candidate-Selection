"""AutoHire AI — Streamlined Automated Resume Screening & Score-Based Email Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = str(Path(__file__).resolve().parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from autohire.ui import tab_auto_screen, tab_details  # noqa: E402
from autohire.ui.state import (  # noqa: E402
    DRY_RUN_BADGE_TEXT,
    LLM_MODES,
    LLM_MODE_OFFLINE,
    NAV_AUTO_PIPELINE,
    NAV_DETAILS_AUDIT,
    RAG_MODES,
    SIMPLE_NAV_SECTIONS,
    UI_CSS,
    build_job_options,
    build_pipeline_snapshot,
    get_db,
    init_session_state,
    load_runtime_config,
    render_badge,
)


def _on_api_key_change() -> None:
    st.session_state["_saved_openai_api_key"] = str(st.session_state.get("openai_api_key_input") or "").strip()


def _on_model_change() -> None:
    raw = str(st.session_state.get("openai_model_input") or "").strip()
    st.session_state["_saved_openai_model"] = raw or "gpt-4o-mini"


def _on_rag_mode_change() -> None:
    st.session_state["_saved_rag_mode"] = st.session_state["sidebar_rag_mode"]


def _on_sidebar_job_change() -> None:
    chosen = int(st.session_state["sidebar_active_job"])
    if chosen != st.session_state.get("active_job_id"):
        st.session_state["active_job_id"] = chosen
        st.session_state["active_rubric_id"] = None
        st.session_state["lb_job_selector"] = chosen
        st.session_state["comm_job_selector"] = chosen


def _render_sidebar(db_jobs: list[dict], smtp_configured: bool) -> None:
    """Render a minimal, laptop-friendly sidebar control panel."""
    with st.sidebar:
        st.markdown("## 🎯 TalentLens AI")
        badge_text = "SMTP Ready (DRY_RUN Default)" if smtp_configured else DRY_RUN_BADGE_TEXT
        st.markdown(render_badge(badge_text, "dryrun"), unsafe_allow_html=True)
        st.divider()

        st.radio(
            "Workspace",
            options=list(SIMPLE_NAV_SECTIONS),
            key="active_section",
        )

        st.divider()
        st.markdown("### 🧠 AI Settings")
        selected_llm_mode = st.radio(
            "LLM Mode",
            options=list(LLM_MODES),
            key="llm_mode",
        )

        if selected_llm_mode == LLM_MODE_OFFLINE:
            st.caption("Using deterministic offline mocks (zero API cost).")
        else:
            if "openai_api_key_input" not in st.session_state:
                st.session_state["openai_api_key_input"] = st.session_state.get("_saved_openai_api_key", "")
            if "openai_model_input" not in st.session_state:
                st.session_state["openai_model_input"] = st.session_state.get("_saved_openai_model", "gpt-4o-mini")

            st.text_input(
                "OpenAI API Key",
                type="password",
                key="openai_api_key_input",
                placeholder="sk-...",
                on_change=_on_api_key_change,
            )
            st.text_input(
                "OpenAI Model",
                key="openai_model_input",
                on_change=_on_model_change,
            )
            st.session_state["_saved_openai_api_key"] = str(
                st.session_state.get("openai_api_key_input") or ""
            ).strip()
            st.session_state["_saved_openai_model"] = (
                str(st.session_state.get("openai_model_input") or "").strip() or "gpt-4o-mini"
            )

        current_rag = st.session_state.get("_saved_rag_mode", "RAG Fusion")
        rag_index = RAG_MODES.index(current_rag) if current_rag in RAG_MODES else 0
        st.selectbox(
            "Retrieval Mode",
            options=list(RAG_MODES),
            index=rag_index,
            key="sidebar_rag_mode",
            on_change=_on_rag_mode_change,
        )

        if db_jobs:
            st.divider()
            job_ids, job_labels = build_job_options(db_jobs)
            pending_job_id = st.session_state.pop("_pending_sidebar_job_id", None)
            if pending_job_id in job_ids:
                st.session_state["sidebar_active_job"] = pending_job_id
            current_job = st.session_state.get("active_job_id")
            if st.session_state.get("sidebar_active_job") not in job_ids:
                st.session_state["sidebar_active_job"] = (
                    current_job if current_job in job_ids else job_ids[0]
                )
            st.selectbox(
                "Active Job",
                options=job_ids,
                format_func=lambda jid: job_labels.get(jid, str(jid)),
                key="sidebar_active_job",
                on_change=_on_sidebar_job_change,
            )


def _render_top_chrome(snapshot: dict) -> None:
    """Render compact Dark-Slate / Teal hero header and 4-card KPI strip."""
    st.markdown(
        """
        <div class="hero-banner">
          <h1>🎯 TalentLens AI — Automated Resume Screening</h1>
          <p>Upload resumes &amp; job description → Screen automatically → Select score cutoff → Email qualifying candidates</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    decisions_display = (
        f"{snapshot['accepted_count']} Acc / "
        f"{snapshot['on_hold_count']} Hold / "
        f"{snapshot['rejected_count']} Rej"
    )
    cards = [
        ("Resumes Loaded", f"{snapshot['total_applications']} ({snapshot['indexed_applications']} indexed)"),
        ("Screened", str(snapshot["screened_count"])),
        ("HR Decisions", decisions_display),
        ("Dispatch Mode", "DRY_RUN (SMTP Ready)" if snapshot.get("smtp_configured") else "DRY_RUN ONLY"),
    ]

    cols = st.columns(4)
    for col, (label, value) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="status-card"><div class="status-label">{label}</div>'
                f'<div class="status-value">{value}</div></div>',
                unsafe_allow_html=True,
            )


def main() -> None:
    """Run the simplified AutoHire AI Streamlit application."""
    st.set_page_config(
        page_title="TalentLens AI — Automated Screening",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(UI_CSS, unsafe_allow_html=True)

    config = load_runtime_config()
    db = get_db(config)
    init_session_state(config, db)

    jobs = db.list_job_descriptions()
    _render_sidebar(jobs, smtp_configured=config.smtp_configured)

    active_job_id = st.session_state.get("active_job_id")
    snapshot = build_pipeline_snapshot(db, active_job_id)
    snapshot["smtp_configured"] = config.smtp_configured
    _render_top_chrome(snapshot)

    section = st.session_state.get("active_section", NAV_AUTO_PIPELINE)
    if section == NAV_DETAILS_AUDIT:
        tab_details.render(db, config)
    else:
        tab_auto_screen.render(db, config)


if __name__ == "__main__":
    main()
