"""Page 1: Dashboard & Overview showing pipeline KPIs and recent workflow activity."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.ui.state import (
    NAV_COMMUNICATION,
    NAV_INGESTION,
    NAV_LEADERBOARD,
    NAV_SCREENING,
    build_pipeline_snapshot,
    faiss_index_exists,
    request_navigation,
)


def render(db: AutoHireDatabase, config: AppConfig) -> None:
    """Render the Dashboard & Overview section."""
    st.subheader("Dashboard & Pipeline Overview")

    active_job_id = st.session_state.get("active_job_id")
    snapshot = build_pipeline_snapshot(db, active_job_id)

    total_apps = snapshot["total_applications"]
    indexed_apps = snapshot["indexed_applications"]
    screened_count = snapshot["screened_count"]
    pending_count = snapshot["pending_count"]
    accepted_count = snapshot["accepted_count"]
    rejected_count = snapshot["rejected_count"]
    on_hold_count = snapshot["on_hold_count"]
    avg_score = snapshot["avg_score"]

    row1 = st.columns(4)
    row1[0].metric(
        "Total Applications",
        total_apps,
        delta=f"{indexed_apps} FAISS-indexed",
    )
    row1[1].metric(
        "Screened Candidates",
        screened_count,
        delta=f"FAISS {'Ready' if faiss_index_exists(config) else 'Not Built'}",
    )
    row1[2].metric(
        "Pending HR Decisions",
        pending_count,
    )
    row1[3].metric(
        "Average Screening Score",
        f"{avg_score:.2f} / 100" if screened_count > 0 else "—",
    )

    row2 = st.columns(3)
    row2[0].metric("Accepted", accepted_count)
    row2[1].metric("Rejected", rejected_count)
    row2[2].metric("On Hold", on_hold_count)

    st.divider()

    if total_apps == 0:
        st.info(
            "No candidate applications have been ingested yet. "
            "Start in Application Ingestion to load the synthetic 6-candidate dataset, upload a CSV, or upload PDFs."
        )
        st.button(
            "Go to Application Ingestion →",
            key="overview_goto_ingestion",
            on_click=request_navigation,
            args=(NAV_INGESTION,),
            type="primary",
        )
    elif not snapshot["jobs"]:
        st.info(
            f"{total_apps} application(s) ready in SQLite. "
            "Next, create and approve a Job Description rubric in Job Description & Screening."
        )
        st.button(
            "Go to Job Description & Screening →",
            key="overview_goto_screening",
            on_click=request_navigation,
            args=(NAV_SCREENING,),
            type="primary",
        )
    else:
        cta_cols = st.columns(3)
        cta_cols[0].button(
            "Application Ingestion",
            key="overview_nav_ingestion",
            on_click=request_navigation,
            args=(NAV_INGESTION,),
            width="stretch",
        )
        cta_cols[1].button(
            "Candidate Leaderboard",
            key="overview_nav_leaderboard",
            on_click=request_navigation,
            args=(NAV_LEADERBOARD,),
            width="stretch",
        )
        cta_cols[2].button(
            "Communication Center & Audit",
            key="overview_nav_comm",
            on_click=request_navigation,
            args=(NAV_COMMUNICATION,),
            width="stretch",
        )

    st.markdown("### Recent Workflow Activity")
    act_col1, act_col2 = st.columns(2)

    with act_col1:
        st.markdown("#### Recent HR Decisions")
        decisions = snapshot["decisions"]
        if decisions:
            dec_df = pd.DataFrame(
                [
                    {
                        "Timestamp": str(row.get("decided_at") or ""),
                        "Applicant ID": str(row.get("external_applicant_id") or ""),
                        "Name": str(row.get("full_name") or "Unknown"),
                        "Transition": f"{row.get('previous_status')} -> {row.get('decision_status')}",
                        "Reason": str(row.get("decision_reason") or "—"),
                        "By": str(row.get("decided_by") or "hr_recruiter"),
                    }
                    for row in decisions[:10]
                ]
            )
            st.dataframe(dec_df, width="stretch", hide_index=True)
        else:
            st.caption("No HR decisions recorded yet.")

    with act_col2:
        st.markdown("#### Recent Simulated Dispatches (DRY_RUN)")
        logs = snapshot["dispatch_logs"]
        if logs:
            log_df = pd.DataFrame(
                [
                    {
                        "Timestamp": str(row.get("dispatched_at") or ""),
                        "Applicant ID": str(row.get("external_applicant_id") or ""),
                        "Recipient": str(row.get("recipient_email") or ""),
                        "Type": str(row.get("email_type") or ""),
                        "Mode": str(row.get("delivery_mode") or "DRY_RUN"),
                        "Status": str(row.get("dispatch_status") or ""),
                    }
                    for row in logs[:10]
                ]
            )
            st.dataframe(log_df, width="stretch", hide_index=True)
        else:
            st.caption("No simulated email dispatches logged yet.")

    st.markdown("#### Job Descriptions")
    jobs = snapshot["jobs"]
    if jobs:
        job_rows = []
        for job in jobs:
            approved = db.get_active_approved_rubric(int(job["id"]))
            job_rows.append(
                {
                    "Job ID": int(job["id"]),
                    "Title": str(job["title"]),
                    "Status": str(job["status"]),
                    "Approved Rubric": f"v{approved.version} ({approved.job_title})" if approved else "Pending Approval",
                    "Created At": str(job["created_at"]),
                }
            )
        st.dataframe(pd.DataFrame(job_rows), width="stretch", hide_index=True)
    else:
        st.caption("No job descriptions created yet.")
