"""Human-in-the-loop candidate leaderboard and decision persistence service."""

from __future__ import annotations

from typing import Any

from autohire.db import AutoHireDatabase
from autohire.schemas import (
    CandidateDecisionInput,
    CandidateDecisionRecord,
    HRDecisionStatus,
)

VALID_HR_DECISIONS: tuple[HRDecisionStatus, ...] = ("ACCEPTED", "REJECTED", "ON_HOLD")


def record_candidate_decision(
    db: AutoHireDatabase,
    *,
    application_id: int,
    job_id: int,
    decision_status: str,
    decision_reason: str | None = None,
    decided_by: str = "hr_recruiter",
) -> CandidateDecisionRecord:
    """Record an explicit HR decision (ACCEPTED, REJECTED, or ON_HOLD) with full audit history."""
    normalized_status = str(decision_status).strip().upper()
    if normalized_status not in VALID_HR_DECISIONS:
        raise ValueError(
            f"Invalid HR decision '{decision_status}'. Must be one of {VALID_HR_DECISIONS}."
        )
    if db.get_application(application_id) is None:
        raise ValueError(f"Application {application_id} not found.")
    if db.get_job_description(job_id) is None:
        raise ValueError(f"Job description {job_id} not found.")

    clean_reason = decision_reason.strip() if isinstance(decision_reason, str) and decision_reason.strip() else None
    clean_actor = decided_by.strip() or "hr_recruiter"

    payload = CandidateDecisionInput(
        application_id=application_id,
        job_id=job_id,
        decision_status=normalized_status,  # type: ignore[arg-type]
        decision_reason=clean_reason,
        decided_by=clean_actor,
    )
    return db.record_decision(payload)


def get_candidate_leaderboard(
    db: AutoHireDatabase,
    job_id: int,
    *,
    rubric_id: int | None = None,
    status_filter: list[str] | tuple[str, ...] | None = None,
    min_score: float = 0.0,
    search_query: str = "",
) -> list[dict[str, Any]]:
    """Query ranked candidates with optional status, score threshold, and text filters."""
    rows = db.get_leaderboard(job_id=job_id, rubric_id=rubric_id)

    allowed_statuses = (
        {s.strip().upper() for s in status_filter if str(s).strip()}
        if status_filter
        else None
    )
    needle = search_query.strip().lower()

    filtered: list[dict[str, Any]] = []
    for row in rows:
        if float(row["total_score"]) < float(min_score):
            continue
        if allowed_statuses is not None and str(row["hr_status"]).upper() not in allowed_statuses:
            continue
        if needle:
            haystack = " ".join(
                str(row.get(field) or "")
                for field in ("external_applicant_id", "full_name", "email", "applied_role")
            ).lower()
            if needle not in haystack:
                continue
        filtered.append(row)

    return filtered


def get_active_candidate_decision(
    db: AutoHireDatabase,
    application_id: int,
    job_id: int,
) -> CandidateDecisionRecord | None:
    """Return the latest active HR decision for an application and job, if any."""
    return db.get_active_decision(application_id, job_id)


def get_decision_history(
    db: AutoHireDatabase,
    *,
    job_id: int | None = None,
    application_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return chronological HR decision audit entries."""
    return db.list_decision_history(job_id=job_id, application_id=application_id)
