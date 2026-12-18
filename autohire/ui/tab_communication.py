"""Page 5: Personalized Communication Center, DRY_RUN Dispatch & Delivery Audit."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.email_dispatcher import DispatchBatchSummary, dispatch_approved_emails
from autohire.services import (
    DraftGenerationSummary,
    approve_email_draft,
    discard_email_draft,
    edit_email_draft,
    export_delivery_audit_csv,
    generate_drafts_for_decided_candidates,
    get_candidate_leaderboard,
    get_decision_history,
    get_delivery_audit_logs,
    list_job_email_drafts,
)
from autohire.ui.state import (
    DRY_RUN_BADGE_TEXT,
    NAV_LEADERBOARD,
    NAV_SCREENING,
    build_job_options,
    render_badge,
    request_navigation,
    resolve_communicator_llm,
    status_badge_variant,
)


def _render_draft_card(db: AutoHireDatabase, draft: dict[str, Any]) -> None:
    """Render an editable email draft card with Save Edits, Approve, and Discard controls."""
    draft_id = int(draft["id"])
    approval_status = str(draft["approval_status"])
    ext_id = str(draft.get("external_applicant_id") or "")
    candidate_name = str(draft.get("full_name") or "Candidate")
    recipient = str(draft.get("recipient_email") or "")
    email_type = str(draft.get("email_type") or "")
    is_edited = bool(draft.get("is_edited"))

    with st.container(border=True):
        h_col1, h_col2 = st.columns([3, 2])
        with h_col1:
            st.markdown(f"**{candidate_name}** (`{ext_id}`) → `{recipient}`")
            st.caption(f"Draft #{draft_id} | Type: `{email_type}` | Updated: `{draft.get('updated_at')}`")
        with h_col2:
            badges = render_badge(approval_status, status_badge_variant(approval_status))
            if is_edited:
                badges += " &nbsp; " + render_badge("EDITED", "dryrun")
            st.markdown(badges, unsafe_allow_html=True)

        subj_key = f"draft_subject_{draft_id}"
        body_key = f"draft_body_{draft_id}"
        loaded_key = f"_draft_loaded_at_{draft_id}"
        updated_stamp = str(draft.get("updated_at") or "")
        if (
            subj_key not in st.session_state
            or body_key not in st.session_state
            or st.session_state.get(loaded_key) != updated_stamp
        ):
            st.session_state[subj_key] = str(draft.get("subject") or "")
            st.session_state[body_key] = str(draft.get("body_text") or "")
            st.session_state[loaded_key] = updated_stamp

        subj_val = st.text_input(
            "Subject",
            key=subj_key,
            disabled=approval_status in ("DISCARDED", "SUPERSEDED"),
        )
        body_val = st.text_area(
            "Body",
            height=190,
            key=body_key,
            disabled=approval_status in ("DISCARDED", "SUPERSEDED"),
        )

        act1, act2, act3 = st.columns(3)
        with act1:
            if st.button(
                "Save Edits",
                key=f"btn_save_draft_{draft_id}",
                disabled=approval_status in ("DISCARDED", "SUPERSEDED"),
                width="stretch",
            ):
                if not subj_val.strip() or not body_val.strip():
                    st.error("Subject and body cannot be empty.")
                else:
                    edit_email_draft(
                        db,
                        draft_id=draft_id,
                        subject=subj_val,
                        body_text=body_val,
                    )
                    st.session_state["_comm_flash"] = f"Saved edits to draft #{draft_id} ({ext_id})."
                    st.rerun()

        with act2:
            if st.button(
                "Approve Draft",
                key=f"btn_approve_draft_{draft_id}",
                type="primary",
                disabled=approval_status in ("APPROVED", "DISCARDED", "SUPERSEDED"),
                width="stretch",
            ):
                if not subj_val.strip() or not body_val.strip():
                    st.error("Subject and body cannot be empty.")
                else:
                    approve_email_draft(
                        db,
                        draft_id=draft_id,
                        subject=subj_val,
                        body_text=body_val,
                        approved_by="hr_recruiter",
                    )
                    st.session_state["_comm_flash"] = f"Approved draft #{draft_id} ({ext_id}) for DRY_RUN dispatch."
                    st.rerun()

        with act3:
            if st.button(
                "Discard Draft",
                key=f"btn_discard_draft_{draft_id}",
                disabled=approval_status in ("DISCARDED", "SUPERSEDED"),
                width="stretch",
            ):
                discard_email_draft(db, draft_id=draft_id)
                st.session_state["_comm_flash"] = f"Discarded draft #{draft_id} ({ext_id})."
                st.rerun()


def render(db: AutoHireDatabase, config: AppConfig) -> None:
    """Render the Communication Center & Delivery Audit section."""
    st.subheader("Communication Center & Delivery Audit")

    st.markdown(render_badge(DRY_RUN_BADGE_TEXT, "dryrun"), unsafe_allow_html=True)
    if config.smtp_configured:
        st.info(
            f"**{DRY_RUN_BADGE_TEXT}:** Dispatch defaults to safe `DRY_RUN` simulation. "
            f"Optional Gmail SMTP (`{config.smtp_email}` via `{config.smtp_host}:{config.smtp_port}`) "
            "is available in Step 3 only when explicitly selected and confirmed by HR."
        )
    else:
        st.info(
            f"**{DRY_RUN_BADGE_TEXT}:** Dispatch defaults to local `DRY_RUN` simulation. "
            "Configure `SMTP_HOST`, `SMTP_EMAIL`, and `SMTP_PASSWORD` in `.env` to enable optional Gmail SMTP."
        )

    if "_comm_flash" in st.session_state:
        st.success(st.session_state.pop("_comm_flash"))

    jobs = db.list_job_descriptions()
    if not jobs:
        st.info("No job postings found yet. Create and approve a rubric in Job Description & Screening first.")
        st.button(
            "Go to Job Description & Screening →",
            key="comm_goto_screening",
            on_click=request_navigation,
            args=(NAV_SCREENING,),
        )
        return

    job_ids, job_labels = build_job_options(jobs)
    active_job_id = st.session_state.get("active_job_id")
    if st.session_state.get("comm_job_selector") not in job_ids:
        st.session_state["comm_job_selector"] = active_job_id if active_job_id in job_ids else job_ids[0]

    selected_job_id = int(
        st.selectbox(
            "Job Posting",
            options=job_ids,
            format_func=lambda jid: job_labels.get(jid, str(jid)),
            key="comm_job_selector",
        )
    )
    st.session_state["active_job_id"] = selected_job_id

    approved_rubric = db.get_active_approved_rubric(selected_job_id)
    leaderboard_rows = get_candidate_leaderboard(db, selected_job_id)

    accepted_count = sum(1 for r in leaderboard_rows if r.get("hr_status") == "ACCEPTED")
    rejected_count = sum(1 for r in leaderboard_rows if r.get("hr_status") == "REJECTED")
    on_hold_count = sum(1 for r in leaderboard_rows if r.get("hr_status") == "ON_HOLD")
    pending_count = sum(1 for r in leaderboard_rows if r.get("hr_status") == "PENDING_REVIEW")

    elig_cols = st.columns(4)
    elig_cols[0].metric("Accepted (Offer Eligible)", accepted_count)
    elig_cols[1].metric("Rejected (Feedback Eligible)", rejected_count)
    elig_cols[2].metric("On Hold (Strictly Skipped)", on_hold_count)
    elig_cols[3].metric("Pending Review (Skipped)", pending_count)

    if accepted_count == 0 and rejected_count == 0:
        st.warning(
            "No ACCEPTED or REJECTED candidates recorded for this job yet. "
            "Record explicit HR decisions on the Candidate Leaderboard before generating drafts."
        )
        st.button(
            "Go to Candidate Leaderboard →",
            key="comm_goto_leaderboard",
            on_click=request_navigation,
            args=(NAV_LEADERBOARD,),
        )

    st.markdown("### Step 1: Generate Personalized Drafts (Agent 3)")
    can_generate = approved_rubric is not None and (accepted_count > 0 or rejected_count > 0)
    if st.button(
        "Generate Communication Drafts",
        key="btn_generate_drafts",
        type="primary",
        disabled=not can_generate,
    ):
        try:
            comm_llm, api_key, model_name = resolve_communicator_llm()
            with st.spinner("Drafting personalized outreach via Agent 3..."):
                summary = generate_drafts_for_decided_candidates(
                    db,
                    job_id=selected_job_id,
                    rubric_id=approved_rubric.id if approved_rubric else None,
                    api_key=api_key,
                    model=model_name,
                    llm=comm_llm,
                )
            st.session_state["last_draft_summary"] = summary
            st.session_state["_comm_flash"] = (
                f"Draft generation finished: {summary.generated_count} new draft(s) created, "
                f"{summary.skipped_on_hold} ON_HOLD candidate(s) skipped."
            )
            st.rerun()
        except ValueError as exc:
            if "Missing OpenAI API key" not in str(exc):
                st.error(f"Draft generation failed: {exc}")
        except Exception as exc:
            st.error(f"Draft generation failed: {exc}")

    last_gen: DraftGenerationSummary | None = st.session_state.get("last_draft_summary")
    if last_gen is not None and last_gen.job_id == selected_job_id:
        st.caption(
            f"Last generation run — Generated: **{last_gen.generated_count}** | "
            f"Skipped ON_HOLD: **{last_gen.skipped_on_hold}** | "
            f"Skipped PENDING_REVIEW: **{last_gen.skipped_pending}** | "
            f"Skipped Existing: **{last_gen.skipped_existing}**"
        )
        for warning_msg in last_gen.missing_email_warnings:
            st.warning(warning_msg)
        for ext_id, err_msg in last_gen.errors.items():
            st.error(f"{ext_id}: {err_msg}")

    st.divider()
    st.markdown("### Step 2: Review, Edit & Approve Drafts")

    all_drafts = list_job_email_drafts(db, selected_job_id)
    active_drafts = [d for d in all_drafts if d["approval_status"] != "SUPERSEDED"]
    superseded_drafts = [d for d in all_drafts if d["approval_status"] == "SUPERSEDED"]

    offer_drafts = [d for d in active_drafts if d["email_type"] == "OFFER_NEXT_STEPS"]
    rejection_drafts = [d for d in active_drafts if d["email_type"] == "REJECTION_FEEDBACK"]

    tab_offer, tab_reject = st.tabs(
        [
            f"Offer / Next-Steps Drafts ({len(offer_drafts)})",
            f"Rejection Feedback Drafts ({len(rejection_drafts)})",
        ]
    )

    with tab_offer:
        if offer_drafts:
            for draft in offer_drafts:
                _render_draft_card(db, draft)
        else:
            st.caption("No Offer / Next-Steps drafts available for this job.")

    with tab_reject:
        if rejection_drafts:
            for draft in rejection_drafts:
                _render_draft_card(db, draft)
        else:
            st.caption("No Rejection Feedback drafts available for this job.")

    if superseded_drafts:
        with st.expander(f"Superseded Drafts ({len(superseded_drafts)})", expanded=False):
            st.caption("Prior drafts automatically invalidated when a candidate's HR decision changed.")
            for draft in superseded_drafts:
                st.write(
                    f"- Draft #{draft['id']} ({draft.get('external_applicant_id')} | "
                    f"{draft.get('email_type')}): `{draft.get('subject')}`"
                )

    st.divider()
    st.markdown("### Step 3: Dispatch Approved Emails")

    approved_drafts = [d for d in all_drafts if d["approval_status"] == "APPROVED"]
    st.write(f"**Approved Drafts Ready for Dispatch:** `{len(approved_drafts)}`")

    delivery_options = [
        "DRY_RUN (Simulated — Default)",
        "SMTP (Live Gmail Delivery)",
    ]
    selected_delivery_label = st.radio(
        "Delivery Mode",
        options=delivery_options,
        index=0,
        horizontal=True,
        key="comm_delivery_mode",
    )
    is_smtp_mode = selected_delivery_label.startswith("SMTP")

    if is_smtp_mode:
        if not config.smtp_configured:
            st.warning(
                "Gmail SMTP credentials (`SMTP_HOST`, `SMTP_EMAIL`, `SMTP_PASSWORD`) are not configured in `.env`. "
                "Switch to `DRY_RUN` or configure credentials in `.env`."
            )
            can_dispatch = False
        else:
            st.warning(
                f"**LIVE GMAIL SMTP MODE ACTIVE:** Approved drafts will be sent via `{config.smtp_host}:{config.smtp_port}` "
                f"from `{config.smtp_email}`. Reserved synthetic `@example.com` demo emails are automatically blocked."
            )
            can_dispatch = len(approved_drafts) > 0
        confirm_label = "I confirm I have reviewed all approved drafts and authorize LIVE Gmail SMTP delivery."
        button_label = "Send Approved Emails via Gmail SMTP"
        chosen_mode = "SMTP"
    else:
        st.info(
            "**DRY_RUN Mode Active:** Simulates delivery, generates UTC audit timestamps, and logs `SIMULATED_SENT` "
            "without sending real external emails."
        )
        can_dispatch = len(approved_drafts) > 0
        confirm_label = "I confirm I have reviewed all approved drafts and authorize simulated DRY_RUN dispatch."
        button_label = "Simulate DRY_RUN Dispatch"
        chosen_mode = "DRY_RUN"

    hr_confirmed = st.checkbox(
        confirm_label,
        key="chk_hr_confirm_dispatch",
    )

    if st.button(
        button_label,
        key="btn_dispatch_dry_run",
        type="primary",
        disabled=not (hr_confirmed and can_dispatch),
    ):
        try:
            dispatch_summary = dispatch_approved_emails(
                db,
                job_id=selected_job_id,
                delivery_mode=chosen_mode,  # type: ignore[arg-type]
                hr_confirmed=hr_confirmed,
                dispatched_by="hr_recruiter",
                config=config,
            )
            st.session_state["last_dispatch_summary"] = dispatch_summary
            st.session_state["_comm_flash"] = (
                f"{chosen_mode} dispatch complete: {dispatch_summary.sent_count} sent, "
                f"{dispatch_summary.blocked_duplicate_count} duplicate(s) blocked, "
                f"{dispatch_summary.failed_count} failure(s)."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Dispatch failed: {exc}")

    last_dispatch: DispatchBatchSummary | None = st.session_state.get("last_dispatch_summary")
    if last_dispatch is not None and last_dispatch.job_id == selected_job_id:
        disp_cols = st.columns(4)
        disp_cols[0].metric("Requested", last_dispatch.total_requested)
        disp_cols[1].metric("Sent / Simulated", last_dispatch.sent_count)
        disp_cols[2].metric("Blocked Duplicates", last_dispatch.blocked_duplicate_count)
        disp_cols[3].metric("Failed", last_dispatch.failed_count)

    st.divider()
    st.markdown("### Step 4: Delivery Audit Log & CSV Export")

    aud_col1, aud_col2 = st.columns(2)
    with aud_col1:
        audit_scope = st.selectbox(
            "Audit Scope",
            options=["Current Job", "All Jobs"],
            index=0,
            key="audit_scope_select",
        )
    with aud_col2:
        audit_status_filter = st.selectbox(
            "Filter Dispatch Status",
            options=["ALL", "SIMULATED_SENT", "SENT", "FAILED", "SIMULATED_FAILED", "BLOCKED_DUPLICATE"],
            index=0,
            key="audit_status_select",
        )

    audit_job_arg = selected_job_id if audit_scope == "Current Job" else None
    audit_status_arg = None if audit_status_filter == "ALL" else audit_status_filter

    audit_logs = get_delivery_audit_logs(
        db,
        job_id=audit_job_arg,
        dispatch_status=audit_status_arg,
    )

    if audit_logs:
        audit_df = pd.DataFrame(
            [
                {
                    "Timestamp (UTC)": str(row.get("dispatched_at") or ""),
                    "Applicant ID": str(row.get("external_applicant_id") or ""),
                    "Candidate Name": str(row.get("full_name") or ""),
                    "Recipient Email": str(row.get("recipient_email") or ""),
                    "Email Type": str(row.get("email_type") or ""),
                    "Mode": str(row.get("delivery_mode") or "DRY_RUN"),
                    "Dispatch Status": str(row.get("dispatch_status") or ""),
                    "Dispatch Notes": str(row.get("smtp_response") or row.get("error_message") or ""),
                    "Dispatched By": str(row.get("dispatched_by") or ""),
                }
                for row in audit_logs
            ]
        )
        st.dataframe(audit_df, width="stretch", hide_index=True)

        csv_bytes = export_delivery_audit_csv(
            db,
            job_id=audit_job_arg,
            dispatch_status=audit_status_arg,
        )
        export_filename = (
            f"autohire_delivery_audit_job_{selected_job_id}.csv"
            if audit_job_arg is not None
            else "autohire_delivery_audit_all.csv"
        )
        st.download_button(
            label="Download Delivery Audit CSV",
            data=csv_bytes,
            file_name=export_filename,
            mime="text/csv",
            key="btn_download_audit_csv",
        )
    else:
        st.caption("No simulated dispatch audit logs recorded yet for the selected filter.")

    decision_history = get_decision_history(db, job_id=selected_job_id)
    with st.expander(f"HR Decision Audit Trail ({len(decision_history)})", expanded=False):
        if decision_history:
            hist_df = pd.DataFrame(
                [
                    {
                        "Decided At (UTC)": str(row.get("decided_at") or ""),
                        "Applicant ID": str(row.get("external_applicant_id") or ""),
                        "Name": str(row.get("full_name") or ""),
                        "Previous Status": str(row.get("previous_status") or ""),
                        "New Status": str(row.get("decision_status") or ""),
                        "Reason": str(row.get("decision_reason") or "—"),
                        "Decided By": str(row.get("decided_by") or ""),
                    }
                    for row in decision_history
                ]
            )
            st.dataframe(hist_df, width="stretch", hide_index=True)
        else:
            st.caption("No HR decisions logged for this job yet.")
