"""Page 4: Candidate Leaderboard, Grounded Evidence Scorecard & Explicit HR Decisions."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.schemas import is_valid_email
from autohire.services import get_candidate_leaderboard, record_candidate_decision
from autohire.ui.state import (
    NAV_COMMUNICATION,
    NAV_SCREENING,
    build_job_options,
    render_badge,
    request_navigation,
    status_badge_variant,
)

DECISION_FILTER_OPTIONS: tuple[str, ...] = (
    "ALL",
    "PENDING_REVIEW",
    "ACCEPTED",
    "REJECTED",
    "ON_HOLD",
)
HR_DECISION_OPTIONS: tuple[str, ...] = ("ACCEPTED", "REJECTED", "ON_HOLD")


def _format_unverified_skill(raw_label: str) -> str:
    text = str(raw_label).strip()
    if "unverified in resume" in text.lower():
        return text
    return f"{text} (Unverified in Resume)"


def _render_candidate_detail(
    db: AutoHireDatabase,
    *,
    job_id: int,
    row: dict[str, Any],
) -> None:
    """Render the detailed 50/25/15/10 scorecard, verbatim evidence, and HR decision form."""
    ext_id = str(row["external_applicant_id"])
    app_id = int(row["application_id"])
    name = str(row.get("full_name") or "Unnamed Candidate")
    email = str(row.get("email") or "").strip()
    applied_role = str(row.get("applied_role") or "—")
    hr_status = str(row.get("hr_status") or "PENDING_REVIEW")
    recommendation = str(row.get("review_recommendation") or "LOW_EVIDENCE_FIT")

    with st.container(border=True):
        head_left, head_right = st.columns([3, 2])
        with head_left:
            st.markdown(f"#### {name} (`{ext_id}`)")
            email_display = email if is_valid_email(email) else "Missing / Invalid Email"
            st.caption(f"Applied Role: **{applied_role}** | Email: **{email_display}** | Source: `{row.get('source_type')}`")
        with head_right:
            status_badge = render_badge(f"HR Status: {hr_status}", status_badge_variant(hr_status))
            advisory_badge = render_badge(
                f"AI Advisory: {recommendation}",
                status_badge_variant(recommendation),
            )
            st.markdown(f"{status_badge} &nbsp; {advisory_badge}", unsafe_allow_html=True)
            st.caption("AI Advisory Only — Requires Explicit HR Decision (No Auto-Rejection)")

        st.markdown(
            f"**Total Deterministic Score:** `{float(row['total_score']):.2f} / 100.00`"
        )

        # 4 Component Scores (50 / 25 / 15 / 10)
        comp_cols = st.columns(4)
        dimensions = [
            ("Technical Skills (50)", float(row["skill_score"]), 50.0),
            ("Experience (25)", float(row["experience_score"]), 25.0),
            ("Projects (15)", float(row["project_score"]), 15.0),
            ("Education (10)", float(row["education_score"]), 10.0),
        ]
        for col, (label, score, max_pts) in zip(comp_cols, dimensions):
            with col:
                st.metric(label, f"{score:.2f} / {max_pts:.0f}")
                st.progress(min(1.0, max(0.0, score / max_pts)))

        # RAG Retrieval Info
        rrf_val = row.get("retrieval_rrf_score")
        rrf_str = f"{float(rrf_val):.4f}" if rrf_val is not None else "N/A"
        st.caption(
            f"**RAG Mode:** `{row.get('rag_mode')}` | **Retrieval RRF Score:** `{rrf_str}` | "
            f"**Model:** `{row.get('llm_model')}` | **Screened At:** `{row.get('screened_at')}`"
        )

        st.divider()

        # Matched vs Unverified Skills
        skill_col1, skill_col2 = st.columns(2)
        with skill_col1:
            st.markdown("##### Matched Skills (Verbatim Evidence)")
            matched_skills = row.get("matched_skills") or []
            if matched_skills:
                for item in matched_skills:
                    skill_name = getattr(item, "skill", None) or (item.get("skill") if isinstance(item, dict) else str(item))
                    category = getattr(item, "category", None) or (item.get("category") if isinstance(item, dict) else "MUST_HAVE")
                    quote = getattr(item, "verbatim_quote", None) or (item.get("verbatim_quote") if isinstance(item, dict) else "")
                    st.markdown(f"- **{skill_name}** (`{category}`)")
                    if quote:
                        st.markdown(
                            f'<div class="quote-callout">"{quote}"</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.caption("No rubric skills verified with verbatim quotes in resume.")

        with skill_col2:
            st.markdown("##### Missing / Unverified Skills")
            missing_skills = row.get("missing_skills") or []
            if missing_skills:
                for skill_label in missing_skills:
                    formatted = _format_unverified_skill(str(skill_label))
                    st.markdown(
                        f"- {render_badge(formatted, 'warning')}",
                        unsafe_allow_html=True,
                    )
            else:
                st.success("All rubric skills verified in resume text.")

        st.divider()

        # Experience / Project / Education Assessments & Evaluation Summary
        ass_col1, ass_col2, ass_col3 = st.columns(3)
        with ass_col1:
            st.markdown("**Experience Assessment**")
            st.write(row.get("experience_assessment") or "—")
        with ass_col2:
            st.markdown("**Project Relevance**")
            st.write(row.get("project_relevance") or "—")
        with ass_col3:
            st.markdown("**Education Assessment**")
            st.write(row.get("education_assessment") or "—")

        st.markdown("**Evaluation Explanation**")
        st.info(str(row.get("evaluation_explanation") or "—"))

        supporting = row.get("supporting_evidence") or []
        if supporting:
            st.markdown("**Supporting Resume Quotes**")
            for quote in supporting:
                st.markdown(
                    f'<div class="quote-callout">"{quote}"</div>',
                    unsafe_allow_html=True,
                )

        with st.expander("View Full Resume Text", expanded=False):
            st.text(str(row.get("resume_text") or ""))

        st.divider()
        st.markdown("##### Explicit HR Decision (Human-in-the-Loop)")

        radio_key = f"hr_decision_radio_{job_id}_{app_id}"
        notes_key = f"hr_decision_notes_{job_id}_{app_id}"
        if st.session_state.get(radio_key) not in HR_DECISION_OPTIONS:
            st.session_state[radio_key] = hr_status if hr_status in HR_DECISION_OPTIONS else "ACCEPTED"
        if notes_key not in st.session_state:
            st.session_state[notes_key] = str(row.get("decision_reason") or "")

        chosen_decision = st.radio(
            "HR Decision",
            options=list(HR_DECISION_OPTIONS),
            horizontal=True,
            key=radio_key,
        )
        decision_notes = st.text_area(
            "HR Decision Notes / Rationale (optional)",
            key=notes_key,
            height=80,
            placeholder="Record interview notes, hold reason, or rejection rationale...",
        )

        if st.button("Save HR Decision", key=f"btn_save_hr_decision_{job_id}_{app_id}", type="primary"):
            try:
                saved = record_candidate_decision(
                    db,
                    application_id=app_id,
                    job_id=job_id,
                    decision_status=chosen_decision,
                    decision_reason=decision_notes or None,
                    decided_by="hr_recruiter",
                )
                st.session_state["_lb_flash"] = (
                    f"Saved HR decision '{saved.decision_status}' for {ext_id} ({name})."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to save HR decision: {exc}")


def render(db: AutoHireDatabase, config: AppConfig) -> None:
    """Render the Candidate Leaderboard & Evidence Scorecard section."""
    st.subheader("Candidate Leaderboard & Evidence Review")

    if "_lb_flash" in st.session_state:
        st.success(st.session_state.pop("_lb_flash"))

    jobs = db.list_job_descriptions()
    if not jobs:
        st.info("No job descriptions exist yet. Create and approve a rubric in Job Description & Screening first.")
        st.button(
            "Go to Job Description & Screening →",
            key="lb_goto_screening",
            on_click=request_navigation,
            args=(NAV_SCREENING,),
        )
        return

    job_ids, job_labels = build_job_options(jobs)
    active_job_id = st.session_state.get("active_job_id")
    if st.session_state.get("lb_job_selector") not in job_ids:
        st.session_state["lb_job_selector"] = active_job_id if active_job_id in job_ids else job_ids[0]

    f_col1, f_col2, f_col3, f_col4 = st.columns([2, 1.5, 1.5, 2])
    with f_col1:
        selected_job_id = st.selectbox(
            "Job Posting",
            options=job_ids,
            format_func=lambda jid: job_labels.get(jid, str(jid)),
            key="lb_job_selector",
        )
    st.session_state["active_job_id"] = int(selected_job_id)

    with f_col2:
        min_score = st.slider(
            "Minimum Score",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=5.0,
            key="lb_min_score",
        )
    with f_col3:
        selected_status = st.selectbox(
            "Decision Status",
            options=list(DECISION_FILTER_OPTIONS),
            index=0,
            key="lb_status_filter",
        )
    with f_col4:
        search_query = st.text_input(
            "Search Candidate",
            value="",
            key="lb_search_query",
            placeholder="ID, name, email, or role...",
        )

    status_arg = None if selected_status == "ALL" else [selected_status]
    filtered_rows = get_candidate_leaderboard(
        db,
        int(selected_job_id),
        status_filter=status_arg,
        min_score=float(min_score),
        search_query=search_query,
    )

    unfiltered_rows = get_candidate_leaderboard(db, int(selected_job_id))
    if not unfiltered_rows:
        st.info(
            "No candidates have been screened for this job yet. "
            "Approve the rubric and run Candidate Screening first."
        )
        st.button(
            "Go to Job Description & Screening →",
            key="lb_empty_goto_screening",
            on_click=request_navigation,
            args=(NAV_SCREENING,),
        )
        return

    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Screened Total", len(unfiltered_rows))
    kpi_cols[1].metric(
        "Pending Review",
        sum(1 for r in unfiltered_rows if r.get("hr_status") == "PENDING_REVIEW"),
    )
    kpi_cols[2].metric(
        "Accepted",
        sum(1 for r in unfiltered_rows if r.get("hr_status") == "ACCEPTED"),
    )
    kpi_cols[3].metric(
        "Rejected",
        sum(1 for r in unfiltered_rows if r.get("hr_status") == "REJECTED"),
    )
    kpi_cols[4].metric(
        "On Hold",
        sum(1 for r in unfiltered_rows if r.get("hr_status") == "ON_HOLD"),
    )

    if not filtered_rows:
        st.warning("No screened candidates match the selected filters.")
        return

    table_rows = [
        {
            "Rank": rank,
            "Applicant ID": str(r["external_applicant_id"]),
            "Name": str(r.get("full_name") or "Unknown"),
            "Applied Role": str(r.get("applied_role") or "—"),
            "Total Score": round(float(r["total_score"]), 2),
            "Skills (50)": round(float(r["skill_score"]), 2),
            "Exp (25)": round(float(r["experience_score"]), 2),
            "Proj (15)": round(float(r["project_score"]), 2),
            "Edu (10)": round(float(r["education_score"]), 2),
            "AI Advisory": str(r["review_recommendation"]),
            "HR Status": str(r["hr_status"]),
        }
        for rank, r in enumerate(filtered_rows, start=1)
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    ext_ids = [str(r["external_applicant_id"]) for r in filtered_rows]
    label_by_ext = {
        str(r["external_applicant_id"]): (
            f"{r['external_applicant_id']} — {r.get('full_name') or 'Unknown'} "
            f"({float(r['total_score']):.1f}/100 | {r['hr_status']})"
        )
        for r in filtered_rows
    }
    row_by_ext = {str(r["external_applicant_id"]): r for r in filtered_rows}

    selected_ext_id = st.selectbox(
        "Select Candidate for Detailed Scorecard & HR Decision",
        options=ext_ids,
        format_func=lambda eid: label_by_ext.get(eid, eid),
        key="lb_selected_candidate",
    )

    _render_candidate_detail(
        db,
        job_id=int(selected_job_id),
        row=row_by_ext[selected_ext_id],
    )

    st.button(
        "Proceed to Communication Center & Audit →",
        key="lb_goto_comm",
        on_click=request_navigation,
        args=(NAV_COMMUNICATION,),
    )
