"""Service layer for JD rubric extraction, HR editing/approval, and approval gating."""

from __future__ import annotations

from typing import Any

from autohire.agents.jd_extractor import extract_jd_rubric
from autohire.db import AutoHireDatabase
from autohire.schemas import JDRubric, JDRubricRecord


class RubricNotApprovedError(PermissionError):
    """Raised when screening is attempted without an explicitly APPROVED JD rubric."""


def create_and_extract_rubric(
    db: AutoHireDatabase,
    raw_description: str,
    *,
    job_title_hint: str | None = None,
    job_id: int | None = None,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    llm: Any | None = None,
) -> JDRubricRecord:
    """Extract a `JDRubric` via Agent 1 and persist it as an unapproved `DRAFT` record."""
    if job_id is not None and db.get_job_description(job_id) is None:
        raise ValueError(f"Job description {job_id} not found")

    rubric = extract_jd_rubric(
        raw_description,
        job_title_hint=job_title_hint,
        api_key=api_key,
        model=model,
        temperature=temperature,
        llm=llm,
    )

    target_job_id = job_id
    if target_job_id is None:
        target_job_id = db.create_job_description(rubric.job_title, raw_description)

    return db.save_jd_rubric(
        target_job_id,
        rubric,
        approval_status="DRAFT",
    )


def approve_jd_rubric(
    db: AutoHireDatabase,
    rubric_id: int,
    *,
    edited_rubric: JDRubric | None = None,
    approved_by: str = "hr_recruiter",
) -> JDRubricRecord:
    """Apply optional HR edits and transition the rubric to `APPROVED`."""
    validated_edit = (
        JDRubric.model_validate(edited_rubric)
        if edited_rubric is not None and not isinstance(edited_rubric, JDRubric)
        else edited_rubric
    )
    clean_approver = approved_by.strip() or "hr_recruiter"
    return db.approve_jd_rubric(
        rubric_id,
        edited_rubric=validated_edit,
        approved_by=clean_approver,
    )


def require_approved_rubric(
    db: AutoHireDatabase,
    job_id: int,
    rubric_id: int | None = None,
) -> JDRubricRecord:
    """Ensure an `APPROVED` rubric exists for `job_id` before candidate screening starts."""
    if rubric_id is not None:
        record = db.get_jd_rubric(rubric_id)
        if record is None:
            raise RubricNotApprovedError(f"Rubric {rubric_id} was not found for job {job_id}.")
        if record.job_id != job_id:
            raise RubricNotApprovedError(
                f"Rubric {rubric_id} belongs to job {record.job_id}, not job {job_id}."
            )
        if record.approval_status != "APPROVED":
            raise RubricNotApprovedError(
                f"Rubric {rubric_id} is currently '{record.approval_status}'; "
                "HR must approve the rubric before screening."
            )
        return record

    active_record = db.get_active_approved_rubric(job_id)
    if active_record is None or active_record.approval_status != "APPROVED":
        raise RubricNotApprovedError(
            f"No approved JD rubric exists for job {job_id}. "
            "HR must extract and approve a rubric before screening."
        )
    return active_record
