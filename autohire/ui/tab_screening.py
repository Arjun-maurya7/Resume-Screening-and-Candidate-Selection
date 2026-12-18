"""Page 3: Job Description Rubric Extraction, HR Approval Gate & RAG Screening."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.demo_assets import load_python_backend_jd
from autohire.ingestion import applications_to_dataframe
from autohire.rag import build_faiss_index
from autohire.schemas import JDRubric, JDRubricRecord
from autohire.services import (
    ScreeningBatchSummary,
    approve_jd_rubric,
    create_and_extract_rubric,
    run_candidate_screening,
)
from autohire.ui.state import (
    NAV_LEADERBOARD,
    RAG_MODES,
    faiss_index_exists,
    get_cached_embedding_model,
    get_current_rubric_for_job,
    get_vectorstore,
    render_badge,
    request_navigation,
    resolve_rubric_llm,
    resolve_screening_llms,
    set_cached_vectorstore,
    status_badge_variant,
)


def _load_synthetic_jd_callback() -> None:
    """Populate JD input fields with the deterministic Python Backend JD."""
    jd_text = load_python_backend_jd()
    st.session_state["jd_raw_text"] = jd_text
    st.session_state["_saved_jd_raw_text"] = jd_text
    st.session_state["jd_title_hint"] = "Python Backend Developer"
    st.session_state["_saved_jd_title_hint"] = "Python Backend Developer"


def _sync_jd_inputs_callback() -> None:
    st.session_state["_saved_jd_title_hint"] = st.session_state.get("jd_title_hint", "")
    st.session_state["_saved_jd_raw_text"] = st.session_state.get("jd_raw_text", "")


def _sync_rubric_editor_state(rubric: JDRubricRecord) -> None:
    """Load rubric field values into editable Streamlit widget keys."""
    st.session_state["rubric_edit_title"] = rubric.job_title
    st.session_state["rubric_edit_min_years"] = float(rubric.min_years_experience)
    st.session_state["rubric_edit_must_have"] = ", ".join(rubric.must_have_skills)
    st.session_state["rubric_edit_nice_to_have"] = ", ".join(rubric.nice_to_have_skills)
    st.session_state["rubric_edit_qualifications"] = "\n".join(rubric.required_qualifications)
    st.session_state["rubric_edit_criteria"] = "\n".join(rubric.evaluation_criteria)
    st.session_state["_editor_loaded_rubric_id"] = rubric.id


def _split_csv_items(raw_text: str) -> list[str]:
    return [part.strip() for part in raw_text.split(",") if part.strip()]


def _split_line_items(raw_text: str) -> list[str]:
    return [line.strip() for line in raw_text.splitlines() if line.strip()]


def _sync_rag_mode_callback() -> None:
    st.session_state["_saved_rag_mode"] = st.session_state["rag_mode"]


def render(db: AutoHireDatabase, config: AppConfig) -> None:
    """Render the Job Description & Screening section."""
    st.subheader("Job Description Rubric & Candidate Screening")

    if "_screening_flash" in st.session_state:
        st.success(st.session_state.pop("_screening_flash"))

    st.markdown("### Step 1: Enter Job Description & Extract Structured Rubric (Agent 1)")
    btn_cols = st.columns([2, 3])
    with btn_cols[0]:
        st.button(
            "Load Synthetic Python Backend JD",
            key="btn_load_synthetic_jd",
            on_click=_load_synthetic_jd_callback,
            width="stretch",
        )
    with btn_cols[1]:
        st.caption("Or paste any custom Job Description below before extracting a rubric.")

    if "jd_title_hint" not in st.session_state:
        st.session_state["jd_title_hint"] = st.session_state.get("_saved_jd_title_hint", "")
    if "jd_raw_text" not in st.session_state:
        st.session_state["jd_raw_text"] = st.session_state.get("_saved_jd_raw_text", "")

    jd_title_hint = st.text_input(
        "Job Title Hint (optional)",
        key="jd_title_hint",
        placeholder="e.g., Python Backend Developer",
        on_change=_sync_jd_inputs_callback,
    )
    jd_raw_text = st.text_area(
        "Job Description",
        key="jd_raw_text",
        height=200,
        placeholder="Paste full job description text (minimum 20 characters)...",
        on_change=_sync_jd_inputs_callback,
    )
    st.session_state["_saved_jd_title_hint"] = jd_title_hint
    st.session_state["_saved_jd_raw_text"] = jd_raw_text

    if st.button("Generate JD Rubric", key="btn_generate_rubric", type="primary"):
        if len(jd_raw_text.strip()) < 20:
            st.warning("Please provide at least 20 characters of Job Description text.")
        else:
            try:
                rubric_llm, api_key, model_name = resolve_rubric_llm()
                with st.spinner("Extracting structured rubric via Agent 1..."):
                    rubric_record = create_and_extract_rubric(
                        db,
                        jd_raw_text,
                        job_title_hint=jd_title_hint or None,
                        api_key=api_key,
                        model=model_name,
                        temperature=config.openai_temperature,
                        llm=rubric_llm,
                    )
                st.session_state["active_job_id"] = rubric_record.job_id
                st.session_state["active_rubric_id"] = rubric_record.id
                st.session_state["_editor_loaded_rubric_id"] = None
                st.session_state["_screening_flash"] = (
                    f"Extracted DRAFT rubric v{rubric_record.version} for '{rubric_record.job_title}'. "
                    "Review and approve it below before screening."
                )
                st.rerun()
            except ValueError as exc:
                if "Missing OpenAI API key" not in str(exc):
                    st.error(f"Rubric extraction validation failed: {exc}")
            except Exception as exc:
                st.error(f"Failed to extract JD rubric: {exc}")

    st.divider()
    st.markdown("### Step 2: Review & Approve Rubric (Human-in-the-Loop Checkpoint 1)")

    active_job_id = st.session_state.get("active_job_id")
    current_rubric = get_current_rubric_for_job(db, active_job_id)

    if current_rubric is not None:
        if (
            st.session_state.get("_editor_loaded_rubric_id") != current_rubric.id
            or "rubric_edit_title" not in st.session_state
        ):
            _sync_rubric_editor_state(current_rubric)

        badge_html = render_badge(
            f"Rubric v{current_rubric.version}: {current_rubric.approval_status}",
            status_badge_variant(current_rubric.approval_status),
        )
        st.markdown(badge_html, unsafe_allow_html=True)
        if current_rubric.approval_status == "APPROVED":
            st.caption(
                f"Approved by `{current_rubric.approved_by}` at `{current_rubric.approved_at}`."
            )
        else:
            st.warning("This rubric is a DRAFT. Screening remains locked until you click Approve Rubric.")

        ed_col1, ed_col2 = st.columns([2, 1])
        with ed_col1:
            edited_title = st.text_input("Job Title", key="rubric_edit_title")
        with ed_col2:
            edited_min_years = st.number_input(
                "Minimum Years Experience",
                min_value=0.0,
                max_value=50.0,
                step=0.5,
                key="rubric_edit_min_years",
            )

        sk_col1, sk_col2 = st.columns(2)
        with sk_col1:
            edited_must = st.text_area(
                "Must-Have Skills (comma-separated)",
                key="rubric_edit_must_have",
                height=100,
            )
        with sk_col2:
            edited_nice = st.text_area(
                "Nice-to-Have Skills (comma-separated)",
                key="rubric_edit_nice_to_have",
                height=100,
            )

        ql_col1, ql_col2 = st.columns(2)
        with ql_col1:
            edited_quals = st.text_area(
                "Required Qualifications (one per line)",
                key="rubric_edit_qualifications",
                height=100,
            )
        with ql_col2:
            edited_criteria = st.text_area(
                "Evaluation Criteria (one per line)",
                key="rubric_edit_criteria",
                height=100,
            )

        if st.button("Approve Rubric", key="btn_approve_rubric", type="primary"):
            try:
                edited_payload = JDRubric(
                    job_title=edited_title,
                    must_have_skills=_split_csv_items(edited_must),
                    nice_to_have_skills=_split_csv_items(edited_nice),
                    min_years_experience=float(edited_min_years),
                    required_qualifications=_split_line_items(edited_quals),
                    evaluation_criteria=_split_line_items(edited_criteria),
                )
                approved = approve_jd_rubric(
                    db,
                    current_rubric.id,
                    edited_rubric=edited_payload,
                    approved_by="hr_recruiter",
                )
                st.session_state["active_rubric_id"] = approved.id
                st.session_state["_editor_loaded_rubric_id"] = None
                st.session_state["_screening_flash"] = (
                    f"Rubric '{approved.job_title}' (v{approved.version}) is now APPROVED for screening."
                )
                st.rerun()
            except (ValidationError, ValueError) as exc:
                st.error(f"Invalid rubric edits: {exc}")
    else:
        st.info("No rubric extracted for an active job yet. Extract a rubric in Step 1 above.")

    st.divider()
    st.markdown("### Step 3: Run RAG Screening & Deterministic 50/25/15/10 Scoring (Agent 2)")

    approved_rubric = db.get_active_approved_rubric(active_job_id) if active_job_id is not None else None
    apps = db.list_applications(job_id=active_job_id) if active_job_id is not None else db.list_applications()

    saved_rag_mode = st.session_state.get("_saved_rag_mode", "RAG Fusion")
    if st.session_state.get("rag_mode") not in RAG_MODES:
        st.session_state["rag_mode"] = saved_rag_mode if saved_rag_mode in RAG_MODES else "RAG Fusion"
    selected_rag_mode = st.selectbox(
        "RAG Mode",
        options=list(RAG_MODES),
        key="rag_mode",
        on_change=_sync_rag_mode_callback,
    )
    st.session_state["_saved_rag_mode"] = selected_rag_mode

    if not apps:
        st.warning("No ingested applications found in SQLite. Go to Application Ingestion first.")
    elif approved_rubric is None:
        st.warning("Candidate screening is disabled until a JD rubric has status APPROVED.")
    else:
        st.caption(
            f"Ready to screen **{len(apps)}** candidate(s) against approved rubric "
            f"**{approved_rubric.job_title}** (v{approved_rubric.version}) using **{selected_rag_mode}**."
        )

    can_screen = approved_rubric is not None and len(apps) > 0
    if st.button(
        "Start Candidate Screening",
        key="btn_start_screening",
        type="primary",
        disabled=not can_screen,
    ):
        if approved_rubric is not None and apps:
            progress_bar = st.progress(0, text="Preparing vectorstore and screening pipeline...")
            status_caption = st.empty()
            try:
                screener_llm, fusion_llm, api_key, model_name = resolve_screening_llms(approved_rubric)
                vs = get_vectorstore(config)
                needs_index = vs is None or any(int(row.get("faiss_indexed") or 0) == 0 for row in apps)
                apps_df = applications_to_dataframe(apps)
                if needs_index:
                    progress_bar.progress(10, text="Building FAISS index for candidate pool...")
                    emb_model = get_cached_embedding_model(config.embedding_model)
                    vs, apps_df = build_faiss_index(
                        apps,
                        embedding_model=emb_model,
                        persist_path=config.autohire_faiss_path,
                        db=db,
                    )
                    set_cached_vectorstore(config, vs)

                def _on_progress(idx: int, total: int, ext_id: str) -> None:
                    pct = int((idx / max(1, total)) * 100)
                    progress_bar.progress(min(100, pct), text=f"Screening {ext_id} ({idx}/{total})...")
                    status_caption.caption(f"Completed {idx}/{total}: {ext_id}")

                summary = run_candidate_screening(
                    db,
                    job_id=approved_rubric.job_id,
                    rubric_id=approved_rubric.id,
                    vectorstore=vs,
                    applications_df=apps_df,
                    rag_mode=selected_rag_mode,
                    screener_llm=screener_llm,
                    fusion_llm=fusion_llm,
                    api_key=api_key,
                    model=model_name,
                    progress_callback=_on_progress,
                )
                st.session_state["last_screening_summary"] = summary
                progress_bar.progress(100, text="Candidate screening complete!")
                st.session_state["_screening_flash"] = (
                    f"Screened {summary.screened_count} of {summary.total_candidates} candidate(s) "
                    f"in {summary.rag_mode} mode."
                )
                st.rerun()
            except ValueError as exc:
                progress_bar.empty()
                if "Missing OpenAI API key" not in str(exc):
                    st.error(f"Screening failed: {exc}")
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Screening failed: {exc}")

    last_summary: ScreeningBatchSummary | None = st.session_state.get("last_screening_summary")
    if last_summary is not None and active_job_id == last_summary.job_id:
        if last_summary.errors:
            st.warning(f"{last_summary.failed_count} candidate(s) encountered screening errors:")
            for ext_id, err_msg in last_summary.errors.items():
                st.error(f"{ext_id}: {err_msg}")

        if last_summary.scorecards:
            preview_rows = [
                {
                    "Applicant ID": sc.external_applicant_id,
                    "Total Score": sc.total_score,
                    "Skills (50)": sc.skill_score,
                    "Exp (25)": sc.experience_score,
                    "Proj (15)": sc.project_score,
                    "Edu (10)": sc.education_score,
                    "AI Advisory": sc.review_recommendation,
                }
                for sc in last_summary.scorecards
            ]
            st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)
            st.button(
                "View Candidate Leaderboard →",
                key="screening_goto_leaderboard",
                on_click=request_navigation,
                args=(NAV_LEADERBOARD,),
            )
