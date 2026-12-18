"""Simplified 3-step Auto-Screen & Score-Based Email Dispatch view."""

from __future__ import annotations

import shutil

import pandas as pd
import streamlit as st

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.demo_assets import load_python_backend_jd, load_synthetic_csv_bytes
from autohire.ingestion import (
    CsvParseError,
    CsvSchemaError,
    ingest_csv,
    ingest_pdfs,
    persist_applications,
)
from autohire.schemas import RAGMode, is_valid_email
from autohire.services import (
    AutoScreenRunSummary,
    ScoreBasedOutreachSummary,
    automate_score_based_outreach,
    export_delivery_audit_csv,
    get_candidate_leaderboard,
    get_delivery_audit_logs,
    run_automated_screening_pipeline,
    select_candidates_by_score,
)
from autohire.ui.state import (
    NAV_DETAILS_AUDIT,
    get_cached_embedding_model,
    is_offline_mode,
    render_badge,
    request_navigation,
    resolve_communicator_llm,
    resolve_rubric_llm,
    resolve_screening_llms,
)


def _load_demo_resumes(db: AutoHireDatabase) -> None:
    raw_bytes = load_synthetic_csv_bytes()
    parsed = ingest_csv(raw_bytes, filename="synthetic_candidates.csv")
    persisted = persist_applications(db, parsed, job_id=None)
    st.session_state["last_ingestion_report"] = persisted
    st.session_state["_auto_flash"] = (
        "success",
        f"Loaded {persisted.ingested_count} demo resume(s) ({persisted.skipped_duplicates} already in database).",
    )


def _load_demo_jd() -> None:
    jd_text = load_python_backend_jd()
    st.session_state["auto_jd_text"] = jd_text
    st.session_state["_saved_jd_raw_text"] = jd_text
    st.session_state["_saved_jd_title_hint"] = "Python Backend Developer"


def _sync_auto_jd() -> None:
    st.session_state["_saved_jd_raw_text"] = st.session_state.get("auto_jd_text", "")


def _clear_candidate_pool(db: AutoHireDatabase, config: AppConfig) -> None:
    """Remove all candidates/resumes and reset the local FAISS index for a fresh candidate batch."""
    if hasattr(db, "clear_applications"):
        deleted = db.clear_applications()
    else:
        # Fallback when Streamlit hot-reloads UI modules before `autohire.db` reloads in memory.
        with db.connection() as conn:
            cursor = conn.execute("DELETE FROM applications")
            deleted = int(cursor.rowcount)
            conn.execute("DELETE FROM candidates")
    if config.autohire_faiss_path.exists():
        shutil.rmtree(config.autohire_faiss_path, ignore_errors=True)
    for key in (
        "_autohire_vectorstore",
        "_autohire_faiss_path",
        "last_ingestion_report",
        "last_screening_summary",
        "last_draft_summary",
        "last_dispatch_summary",
        "last_auto_outreach",
        "_auto_warnings",
    ):
        st.session_state.pop(key, None)
    st.session_state["_auto_flash"] = (
        "success",
        f"Cleared {deleted} candidate(s) and reset the vector index. Upload new resumes or load demo data.",
    )


def render(db: AutoHireDatabase, config: AppConfig) -> None:
    """Render the streamlined Resumes + JD -> Score Cutoff -> One-Click Email workflow."""
    if "_auto_flash" in st.session_state:
        level, msg = st.session_state.pop("_auto_flash")
        if level == "warning":
            st.warning(msg)
        else:
            st.success(msg)

    # ------------------------------------------------------------------
    # STEP 1: Resumes + Job Description -> 1-Click Automated Screening
    # ------------------------------------------------------------------
    st.markdown("### 1. Upload Resumes & Job Description")

    col_res, col_jd = st.columns(2, gap="large")

    with col_res:
        apps = db.list_applications()
        st.markdown(f"**Resumes in Pool:** `{len(apps)}`")
        btn_demo_col, btn_clear_col = st.columns([2, 1])
        with btn_demo_col:
            if st.button("Load Demo Resumes (6 Candidates)", key="btn_auto_load_demo_resumes", width="stretch"):
                try:
                    _load_demo_resumes(db)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load demo resumes: {exc}")
        with btn_clear_col:
            if st.button(
                "Clear Pool",
                key="btn_auto_clear_pool",
                disabled=len(apps) == 0,
                width="stretch",
                help="Remove current candidates and reset the FAISS index before loading a different candidate list.",
            ):
                _clear_candidate_pool(db, config)
                st.rerun()

        uploaded_files = st.file_uploader(
            "Upload CSV (Google Form / ID+Resume) or PDF Resumes",
            type=["csv", "pdf"],
            accept_multiple_files=True,
            key="auto_file_uploader",
        )
        default_role = st.text_input(
            "Applied Role (optional for PDFs)",
            value="",
            key="auto_default_role",
            placeholder="e.g., Python Backend Developer",
        )
        if st.button(
            "Save Uploaded Resumes",
            key="btn_auto_ingest_files",
            disabled=not uploaded_files,
            width="stretch",
        ):
            csv_files = [f for f in uploaded_files if f.name.lower().endswith(".csv")]
            pdf_files = [(f.name, f.getvalue()) for f in uploaded_files if f.name.lower().endswith(".pdf")]
            total_new = 0
            total_dups = 0
            all_warnings: list[str] = []
            try:
                for csv_file in csv_files:
                    parsed = ingest_csv(
                        csv_file.getvalue(),
                        filename=csv_file.name,
                        default_applied_role=default_role or None,
                    )
                    persisted = persist_applications(db, parsed, job_id=None)
                    total_new += persisted.ingested_count
                    total_dups += persisted.skipped_duplicates
                    all_warnings.extend(persisted.warnings)
                if pdf_files:
                    parsed_pdfs = ingest_pdfs(pdf_files, default_applied_role=default_role or None)
                    persisted_pdfs = persist_applications(db, parsed_pdfs, job_id=None)
                    total_new += persisted_pdfs.ingested_count
                    total_dups += persisted_pdfs.skipped_duplicates
                    all_warnings.extend(persisted_pdfs.warnings)
                st.session_state["_auto_flash"] = (
                    "warning" if all_warnings and total_new == 0 else "success",
                    f"Saved {total_new} new resume(s), skipped {total_dups} duplicate(s)."
                    + (f" ({len(all_warnings)} warning(s))" if all_warnings else ""),
                )
                if all_warnings:
                    st.session_state["_auto_warnings"] = all_warnings
                st.rerun()
            except (CsvSchemaError, CsvParseError, ValueError) as exc:
                st.error(f"Upload error: {exc}")

        if "_auto_warnings" in st.session_state:
            with st.expander(f"Upload Warnings ({len(st.session_state['_auto_warnings'])})", expanded=False):
                for w in st.session_state["_auto_warnings"]:
                    st.warning(w)

    with col_jd:
        if "auto_jd_text" not in st.session_state:
            st.session_state["auto_jd_text"] = st.session_state.get("_saved_jd_raw_text", "")
        st.button(
            "Load Demo Python Backend JD",
            key="btn_auto_load_demo_jd",
            on_click=_load_demo_jd,
            width="stretch",
        )
        jd_text = st.text_area(
            "Job Description",
            height=190,
            key="auto_jd_text",
            on_change=_sync_auto_jd,
            placeholder="Paste job requirements here (skills, years of experience, qualifications)...",
        )
        st.session_state["_saved_jd_raw_text"] = jd_text

    apps_now = db.list_applications()
    can_auto_screen = len(apps_now) > 0 and len(jd_text.strip()) >= 20

    if st.button(
        "Run Automated Screening & Scoring",
        key="btn_run_auto_screen",
        type="primary",
        disabled=not can_auto_screen,
        width="stretch",
    ):
        try:
            rubric_llm, api_key, model_name = resolve_rubric_llm()
            rag_mode: RAGMode = st.session_state.get("_saved_rag_mode", "RAG Fusion")

            progress_bar = st.progress(0.0, text="Building vector index & extracting JD rubric...")
            emb_model = get_cached_embedding_model(config.embedding_model)

            def _on_progress(current: int, total: int, ext_id: str) -> None:
                frac = min(1.0, max(0.0, current / max(1, total)))
                progress_bar.progress(frac, text=f"Screening {ext_id} ({current}/{total})...")

            if is_offline_mode():
                from autohire.demo_assets import OfflineMockFusionLLM, make_offline_screener_for_rubric

                fusion_llm = OfflineMockFusionLLM()
                screener_factory = lambda rubric: make_offline_screener_for_rubric(rubric)
            else:
                fusion_llm = None
                screener_factory = None

            auto_summary: AutoScreenRunSummary = run_automated_screening_pipeline(
                db,
                raw_jd_text=jd_text,
                job_title_hint=st.session_state.get("_saved_jd_title_hint") or None,
                rag_mode=rag_mode,
                embedding_model=emb_model,
                embedding_model_name=config.embedding_model,
                persist_faiss_path=config.autohire_faiss_path,
                rubric_llm=rubric_llm,
                screener_llm_factory=screener_factory,
                fusion_llm=fusion_llm,
                api_key=api_key,
                model=model_name,
                progress_callback=_on_progress,
            )
            progress_bar.progress(1.0, text="Automated screening complete.")

            st.session_state["active_job_id"] = auto_summary.job_id
            st.session_state["active_rubric_id"] = auto_summary.rubric.id
            st.session_state["_pending_sidebar_job_id"] = auto_summary.job_id
            st.session_state["lb_job_selector"] = auto_summary.job_id
            st.session_state["comm_job_selector"] = auto_summary.job_id
            st.session_state["last_screening_summary"] = auto_summary.screening
            st.session_state["_auto_flash"] = (
                "success",
                f"Screened {auto_summary.screening.screened_count} candidate(s) for "
                f"'{auto_summary.rubric.job_title}'!",
            )
            st.rerun()
        except ValueError as exc:
            if "Missing OpenAI API key" not in str(exc):
                st.error(f"Screening failed: {exc}")
        except Exception as exc:
            st.error(f"Automated screening failed: {exc}")

    if not can_auto_screen:
        st.caption("Load or upload at least 1 resume and enter a job description (20+ chars) to enable screening.")

    # ------------------------------------------------------------------
    # STEP 2: Pick Score Threshold & See Exact Qualifying Count
    # ------------------------------------------------------------------
    active_job_id = st.session_state.get("active_job_id")
    if active_job_id is None:
        return

    leaderboard = get_candidate_leaderboard(db, active_job_id)
    if not leaderboard:
        return

    st.divider()
    st.markdown("### 2. Select Score Cutoff — Choose Who Receives Emails")

    approved_rubric = db.get_active_approved_rubric(active_job_id)
    if approved_rubric is not None:
        with st.expander(f"Approved Rubric: {approved_rubric.job_title} (v{approved_rubric.version})", expanded=False):
            st.write(f"**Must-Have:** {', '.join(approved_rubric.must_have_skills)}")
            st.write(f"**Nice-to-Have:** {', '.join(approved_rubric.nice_to_have_skills) or 'None'}")
            st.write(f"**Min Experience:** `{approved_rubric.min_years_experience:.1f}` yrs")

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 2])
    with ctrl_col1:
        min_score = st.slider(
            "Minimum Score to Shortlist & Email",
            min_value=0,
            max_value=100,
            value=75,
            step=1,
            key="auto_min_score",
        )
    with ctrl_col2:
        max_count = int(
            st.number_input(
                "Max People (0 = All qualifying)",
                min_value=0,
                max_value=max(1, len(leaderboard)),
                value=0,
                step=1,
                key="auto_max_count",
            )
        )
    with ctrl_col3:
        reject_below = st.checkbox(
            "Also send rejection feedback to candidates below cutoff",
            value=False,
            key="auto_reject_below",
        )

    selected_rows, remaining_rows = select_candidates_by_score(
        leaderboard,
        min_score=float(min_score),
        max_count=max_count if max_count > 0 else None,
    )

    valid_selected_emails = [r for r in selected_rows if is_valid_email(r.get("email"))]
    valid_rejected_emails = [r for r in remaining_rows if reject_below and is_valid_email(r.get("email"))]
    total_emails_to_send = len(valid_selected_emails) + len(valid_rejected_emails)

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Total Screened", len(leaderboard))
    kpi_cols[1].metric(f"Qualify (Score >= {min_score})", len(selected_rows))
    kpi_cols[2].metric("Emails to Send", total_emails_to_send)
    avg_score = sum(float(r["total_score"]) for r in leaderboard) / len(leaderboard)
    kpi_cols[3].metric("Average Score", f"{avg_score:.1f} / 100")

    selected_ids_set = {int(r["application_id"]) for r in selected_rows}
    preview_rows = []
    for rank_idx, row in enumerate(leaderboard, start=1):
        app_id = int(row["application_id"])
        is_sel = app_id in selected_ids_set
        has_mail = is_valid_email(row.get("email"))
        if is_sel:
            action_label = "EMAIL (Selected / Accept)" if has_mail else "Selected (No Email)"
        elif reject_below:
            action_label = "EMAIL (Rejection Feedback)" if has_mail else "Below Cutoff (No Email)"
        else:
            action_label = "Skip (On Hold)"

        preview_rows.append(
            {
                "Rank": rank_idx,
                "ID": str(row["external_applicant_id"]),
                "Name": str(row.get("full_name") or "Candidate"),
                "Email": str(row.get("email") or "Missing"),
                "Score": round(float(row["total_score"]), 2),
                "Skills (50)": round(float(row["skill_score"]), 1),
                "Exp (25)": round(float(row["experience_score"]), 1),
                "Proj (15)": round(float(row["project_score"]), 1),
                "Edu (10)": round(float(row["education_score"]), 1),
                "Planned Action": action_label,
                "Current HR Status": str(row.get("hr_status") or "PENDING_REVIEW"),
            }
        )

    st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)

    missing_selected = [
        f"{r.get('full_name') or r['external_applicant_id']} ({r['external_applicant_id']})"
        for r in selected_rows
        if not is_valid_email(r.get("email"))
    ]
    if missing_selected:
        st.warning("Qualifying candidate(s) missing a valid email address: " + ", ".join(missing_selected))

    # ------------------------------------------------------------------
    # STEP 3: One-Click Automated Email Dispatch
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### 3. Send Emails to Qualifying Candidates")

    delivery_options = [
        "DRY_RUN (Simulated — Safe Default)",
        "SMTP (Live Gmail Delivery)",
    ]
    selected_mode_label = st.radio(
        "Delivery Mode",
        options=delivery_options,
        index=0,
        horizontal=True,
        key="auto_delivery_mode",
    )
    is_smtp = selected_mode_label.startswith("SMTP")
    chosen_mode = "SMTP" if is_smtp else "DRY_RUN"

    if is_smtp:
        if not config.smtp_configured:
            st.warning("Gmail SMTP credentials are not configured in `.env`. Switch to DRY_RUN or configure `.env`.")
            smtp_ready = False
        else:
            st.warning(
                f"**LIVE GMAIL SMTP ACTIVE:** Emails will be sent from `{config.smtp_email}` via `{config.smtp_host}:{config.smtp_port}`. "
                "Reserved `@example.com` demo addresses are safely blocked."
            )
            smtp_ready = True
    else:
        st.info("**DRY_RUN Active:** Simulates sending, creates email drafts + audit logs, and sends zero real emails.")
        smtp_ready = True

    hr_confirmed = st.checkbox(
        f"I confirm generating and sending emails to {total_emails_to_send} candidate(s) in {chosen_mode} mode.",
        key="auto_confirm_send",
    )

    can_send = hr_confirmed and smtp_ready and total_emails_to_send > 0
    btn_label = f"Send {chosen_mode} Emails to {total_emails_to_send} Candidate(s)"
    if st.button(btn_label, key="btn_auto_send_emails", type="primary", disabled=not can_send, width="stretch"):
        try:
            comm_llm, api_key, model_name = resolve_communicator_llm()
            with st.spinner(f"Generating personalized emails & dispatching ({chosen_mode})..."):
                outreach_summary: ScoreBasedOutreachSummary = automate_score_based_outreach(
                    db,
                    job_id=active_job_id,
                    rubric_id=approved_rubric.id if approved_rubric else None,
                    min_score=float(min_score),
                    max_count=max_count if max_count > 0 else None,
                    reject_below_cutoff=reject_below,
                    delivery_mode=chosen_mode,  # type: ignore[arg-type]
                    hr_confirmed=True,
                    decided_by="hr_recruiter",
                    config=config,
                    llm=comm_llm,
                    api_key=api_key,
                    model=model_name,
                )
            st.session_state["last_auto_outreach"] = outreach_summary
            st.session_state["_auto_flash"] = (
                "success",
                f"Done ({chosen_mode})! Sent: {outreach_summary.dispatch_summary.sent_count}, "
                f"Blocked Duplicates: {outreach_summary.dispatch_summary.blocked_duplicate_count}, "
                f"Failed: {outreach_summary.dispatch_summary.failed_count}.",
            )
            st.rerun()
        except ValueError as exc:
            if "Missing OpenAI API key" not in str(exc):
                st.error(f"Email automation failed: {exc}")
        except Exception as exc:
            st.error(f"Email automation failed: {exc}")

    last_outreach: ScoreBasedOutreachSummary | None = st.session_state.get("last_auto_outreach")
    if last_outreach is not None and last_outreach.job_id == active_job_id:
        with st.expander(f"Generated Emails Preview ({len(last_outreach.approved_drafts)})", expanded=True):
            for draft in last_outreach.approved_drafts:
                st.markdown(
                    f"**{draft.recipient_email}** — `{draft.email_type}` &nbsp; "
                    + render_badge(draft.approval_status, "approved"),
                    unsafe_allow_html=True,
                )
                st.caption(f"Subject: {draft.subject}")
                st.text(draft.body_text)
                st.divider()

    logs = get_delivery_audit_logs(db, job_id=active_job_id)
    if logs:
        with st.expander(f"Dispatch Audit Log ({len(logs)} entries)", expanded=False):
            audit_df = pd.DataFrame(
                [
                    {
                        "Time (UTC)": r["dispatched_at"],
                        "ID": r["external_applicant_id"],
                        "Recipient": r["recipient_email"],
                        "Mode": r["delivery_mode"],
                        "Status": r["dispatch_status"],
                        "Notes": r.get("smtp_response") or r.get("error_message") or "",
                    }
                    for r in logs
                ]
            )
            st.dataframe(audit_df, width="stretch", hide_index=True)
            st.download_button(
                "Download Delivery Audit CSV",
                data=export_delivery_audit_csv(db, job_id=active_job_id),
                file_name=f"autohire_delivery_audit_job_{active_job_id}.csv",
                mime="text/csv",
                key="btn_auto_download_audit_csv",
            )

    st.button(
        "Inspect Detailed Scorecards & Verbatim Quotes →",
        key="btn_auto_goto_details",
        on_click=request_navigation,
        args=(NAV_DETAILS_AUDIT,),
    )
