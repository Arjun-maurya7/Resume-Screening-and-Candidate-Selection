"""Service layer for email draft generation, inline HR editing, and approval/discard workflow."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from autohire.agents.communicator import generate_candidate_email
from autohire.db import AutoHireDatabase
from autohire.schemas import EmailDraftRecord, is_valid_email
from autohire.services.rubric_service import require_approved_rubric


class DraftGenerationSummary(BaseModel):
    """Summary returned after Agent 3 generates drafts for decided candidates."""

    job_id: int
    generated_count: int = Field(default=0, ge=0)
    skipped_on_hold: int = Field(default=0, ge=0)
    skipped_pending: int = Field(default=0, ge=0)
    skipped_existing: int = Field(default=0, ge=0)
    missing_email_warnings: list[str] = Field(default_factory=list)
    errors: dict[str, str] = Field(default_factory=dict)
    drafts: list[EmailDraftRecord] = Field(default_factory=list)


def generate_drafts_for_decided_candidates(
    db: AutoHireDatabase,
    *,
    job_id: int,
    rubric_id: int | None = None,
    application_ids: list[int] | None = None,
    regenerate: bool = False,
    api_key: str | None = None,
    model: str | None = None,
    llm: Any | None = None,
) -> DraftGenerationSummary:
    """Generate personalized drafts solely for ACCEPTED and REJECTED candidates."""
    approved_rubric = require_approved_rubric(db, job_id, rubric_id=rubric_id)

    leaderboard_by_app: dict[int, dict[str, Any]] = {
        int(row["application_id"]): row
        for row in db.get_leaderboard(job_id=job_id, rubric_id=approved_rubric.id)
    }

    target_apps = db.list_applications(job_id=job_id)
    if application_ids is not None:
        allowed_ids = set(application_ids)
        target_apps = [app for app in target_apps if int(app["id"]) in allowed_ids]

    existing_drafts = db.list_email_drafts(job_id=job_id)
    active_draft_decision_ids: set[int] = {
        int(d["decision_id"])
        for d in existing_drafts
        if d["approval_status"] in ("DRAFT", "APPROVED")
    }

    generated_drafts: list[EmailDraftRecord] = []
    missing_email_warnings: list[str] = []
    errors: dict[str, str] = {}
    skipped_on_hold = 0
    skipped_pending = 0
    skipped_existing = 0

    for app_row in target_apps:
        app_id = int(app_row["id"])
        ext_id = str(app_row["external_applicant_id"])
        decision = db.get_active_decision(app_id, job_id)

        if decision is None:
            skipped_pending += 1
            continue
        if decision.decision_status == "ON_HOLD":
            skipped_on_hold += 1
            continue
        if decision.decision_status not in ("ACCEPTED", "REJECTED"):
            skipped_pending += 1
            continue

        if not regenerate and decision.id in active_draft_decision_ids:
            skipped_existing += 1
            continue

        recipient_email = str(app_row.get("email") or "").strip()
        if not is_valid_email(recipient_email):
            missing_email_warnings.append(
                f"Applicant {ext_id} ({app_row.get('full_name') or 'Unknown'}) is {decision.decision_status} "
                "but lacks a valid email address; skipped draft generation."
            )
            continue

        candidate_context = dict(app_row)
        if app_id in leaderboard_by_app:
            candidate_context.update(leaderboard_by_app[app_id])

        try:
            draft_schema = generate_candidate_email(
                approved_rubric,
                candidate_context,
                decision.decision_status,
                api_key=api_key,
                model=model,
                llm=llm,
            )
            saved_draft = db.create_email_draft(
                application_id=app_id,
                job_id=job_id,
                decision_id=decision.id,
                recipient_email=recipient_email,
                draft=draft_schema,
            )
            generated_drafts.append(saved_draft)
        except Exception as exc:
            errors[ext_id] = str(exc)

    return DraftGenerationSummary(
        job_id=job_id,
        generated_count=len(generated_drafts),
        skipped_on_hold=skipped_on_hold,
        skipped_pending=skipped_pending,
        skipped_existing=skipped_existing,
        missing_email_warnings=missing_email_warnings,
        errors=errors,
        drafts=generated_drafts,
    )


def edit_email_draft(
    db: AutoHireDatabase,
    *,
    draft_id: int,
    subject: str,
    body_text: str,
) -> EmailDraftRecord:
    """Save recruiter edits to a draft without approving it yet."""
    return db.update_email_draft(
        draft_id,
        subject=subject,
        body_text=body_text,
        approval_status=None,
    )


def approve_email_draft(
    db: AutoHireDatabase,
    *,
    draft_id: int,
    subject: str | None = None,
    body_text: str | None = None,
    approved_by: str = "hr_recruiter",
) -> EmailDraftRecord:
    """Persist optional inline edits and mark a draft APPROVED for dispatch."""
    existing = db.get_email_draft(draft_id)
    if existing is None:
        raise ValueError(f"Email draft {draft_id} not found.")
    if existing.approval_status in ("DISCARDED", "SUPERSEDED"):
        raise ValueError(f"Cannot approve draft {draft_id} with status '{existing.approval_status}'.")

    return db.update_email_draft(
        draft_id,
        subject=subject if subject is not None else existing.subject,
        body_text=body_text if body_text is not None else existing.body_text,
        approval_status="APPROVED",
        approved_by=approved_by.strip() or "hr_recruiter",
    )


def discard_email_draft(
    db: AutoHireDatabase,
    *,
    draft_id: int,
) -> EmailDraftRecord:
    """Mark a draft DISCARDED so it can never be dispatched."""
    existing = db.get_email_draft(draft_id)
    if existing is None:
        raise ValueError(f"Email draft {draft_id} not found.")
    return db.update_email_draft(
        draft_id,
        subject=existing.subject,
        body_text=existing.body_text,
        approval_status="DISCARDED",
    )


def list_job_email_drafts(
    db: AutoHireDatabase,
    job_id: int,
    *,
    approval_status: str | None = None,
) -> list[dict[str, Any]]:
    """List email drafts for a job with optional approval status filter."""
    return db.list_email_drafts(job_id=job_id, approval_status=approval_status)
