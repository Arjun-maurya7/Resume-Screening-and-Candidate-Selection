"""Score-cutoff automation service composing Stage 2-5 ingestion, screening, decisions, and outreach."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from autohire.config import AppConfig
from autohire.db import AutoHireDatabase
from autohire.email_dispatcher import DispatchBatchSummary, dispatch_approved_emails
from autohire.ingestion import applications_to_dataframe
from autohire.rag import build_faiss_index
from autohire.schemas import DeliveryMode, EmailDraftRecord, JDRubricRecord, RAGMode, is_valid_email
from autohire.services.communication_service import (
    DraftGenerationSummary,
    approve_email_draft,
    generate_drafts_for_decided_candidates,
)
from autohire.services.decision_service import get_candidate_leaderboard, record_candidate_decision
from autohire.services.rubric_service import approve_jd_rubric, create_and_extract_rubric
from autohire.services.screening_service import ScreeningBatchSummary, run_candidate_screening


class AutoScreenRunSummary(BaseModel):
    """Result of one-click automated indexing, rubric extraction/approval, and screening."""

    job_id: int
    rubric: JDRubricRecord
    screening: ScreeningBatchSummary
    leaderboard_count: int = Field(ge=0)


class ScoreBasedOutreachSummary(BaseModel):
    """Result of selecting candidates by score cutoff and generating/approving/dispatching emails."""

    job_id: int
    min_score: float
    max_count: int | None = None
    reject_below_cutoff: bool = False
    selected_applicant_ids: list[str] = Field(default_factory=list)
    selected_application_ids: list[int] = Field(default_factory=list)
    non_selected_applicant_ids: list[str] = Field(default_factory=list)
    missing_email_applicant_ids: list[str] = Field(default_factory=list)
    draft_summary: DraftGenerationSummary
    approved_drafts: list[EmailDraftRecord] = Field(default_factory=list)
    dispatch_summary: DispatchBatchSummary


def select_candidates_by_score(
    leaderboard_rows: list[dict[str, Any]],
    *,
    min_score: float,
    max_count: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split ranked leaderboard candidates into qualifying (selected) and below-cutoff lists."""
    ordered = sorted(
        leaderboard_rows,
        key=lambda row: (-float(row["total_score"]), int(row["application_id"])),
    )
    qualifying = [row for row in ordered if float(row["total_score"]) >= float(min_score)]
    if max_count is not None and max_count > 0:
        selected = qualifying[:max_count]
    else:
        selected = qualifying

    selected_app_ids = {int(row["application_id"]) for row in selected}
    remaining = [row for row in ordered if int(row["application_id"]) not in selected_app_ids]
    return selected, remaining


def run_automated_screening_pipeline(
    db: AutoHireDatabase,
    *,
    raw_jd_text: str,
    job_title_hint: str | None = None,
    rag_mode: RAGMode = "RAG Fusion",
    embedding_model: Any | None = None,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    persist_faiss_path: Any | None = None,
    vectorstore: Any | None = None,
    rubric_llm: Any | None = None,
    screener_llm_factory: Callable[[JDRubricRecord], Any] | None = None,
    screener_llm: Any | None = None,
    fusion_llm: Any | None = None,
    api_key: str | None = None,
    model: str | None = None,
    approved_by: str = "hr_recruiter",
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> AutoScreenRunSummary:
    """Automate FAISS indexing, rubric extraction + approval, and full-pool RAG screening."""
    app_rows = db.list_applications()
    if not app_rows:
        raise ValueError("No candidate applications are loaded yet. Upload a CSV/PDF or load demo resumes first.")

    resolved_df = applications_to_dataframe(app_rows)
    resolved_vs = vectorstore
    if resolved_vs is None or any(int(r.get("faiss_indexed") or 0) == 0 for r in app_rows):
        resolved_vs, resolved_df = build_faiss_index(
            app_rows,
            embedding_model=embedding_model,
            embedding_model_name=embedding_model_name,
            persist_path=persist_faiss_path,
            db=db,
        )

    draft_rubric = create_and_extract_rubric(
        db,
        raw_jd_text,
        job_title_hint=job_title_hint,
        api_key=api_key,
        model=model,
        llm=rubric_llm,
    )
    approved_rubric = approve_jd_rubric(db, draft_rubric.id, approved_by=approved_by)

    resolved_screener_llm = (
        screener_llm_factory(approved_rubric) if screener_llm_factory is not None else screener_llm
    )

    screening_summary = run_candidate_screening(
        db,
        job_id=approved_rubric.job_id,
        rubric_id=approved_rubric.id,
        vectorstore=resolved_vs,
        applications_df=resolved_df,
        application_ids=[int(r["id"]) for r in app_rows],
        rag_mode=rag_mode,
        screener_llm=resolved_screener_llm,
        fusion_llm=fusion_llm,
        api_key=api_key,
        model=model,
        progress_callback=progress_callback,
    )
    leaderboard = get_candidate_leaderboard(db, approved_rubric.job_id, rubric_id=approved_rubric.id)

    return AutoScreenRunSummary(
        job_id=approved_rubric.job_id,
        rubric=approved_rubric,
        screening=screening_summary,
        leaderboard_count=len(leaderboard),
    )


def automate_score_based_outreach(
    db: AutoHireDatabase,
    *,
    job_id: int,
    rubric_id: int | None = None,
    min_score: float,
    max_count: int | None = None,
    reject_below_cutoff: bool = False,
    delivery_mode: DeliveryMode = "DRY_RUN",
    hr_confirmed: bool = False,
    decided_by: str = "hr_recruiter",
    config: AppConfig | None = None,
    smtp_factory: Callable[..., Any] | None = None,
    llm: Any | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> ScoreBasedOutreachSummary:
    """Apply score-cutoff HR decisions, generate & approve drafts, and dispatch emails."""
    if not hr_confirmed:
        raise PermissionError("Explicit HR confirmation (`hr_confirmed=True`) is required before sending emails.")

    leaderboard = get_candidate_leaderboard(db, job_id=job_id, rubric_id=rubric_id)
    if not leaderboard:
        raise ValueError(f"No screened candidates found for job_id={job_id}.")

    selected_rows, remaining_rows = select_candidates_by_score(
        leaderboard,
        min_score=min_score,
        max_count=max_count,
    )

    selected_app_ids: list[int] = []
    selected_ext_ids: list[str] = []
    missing_email_ext_ids: list[str] = []

    for row in selected_rows:
        app_id = int(row["application_id"])
        ext_id = str(row["external_applicant_id"])
        selected_app_ids.append(app_id)
        selected_ext_ids.append(ext_id)
        if not is_valid_email(row.get("email")):
            missing_email_ext_ids.append(ext_id)
        record_candidate_decision(
            db,
            application_id=app_id,
            job_id=job_id,
            decision_status="ACCEPTED",
            decision_reason=f"Auto-shortlisted at score >= {min_score:.1f}",
            decided_by=decided_by,
        )

    non_selected_ext_ids: list[str] = []
    target_decision_app_ids = list(selected_app_ids)
    below_status = "REJECTED" if reject_below_cutoff else "ON_HOLD"
    below_reason = (
        f"Score below cutoff ({min_score:.1f})"
        if reject_below_cutoff
        else f"Not selected (score below {min_score:.1f}); kept ON_HOLD with no email sent"
    )

    for row in remaining_rows:
        app_id = int(row["application_id"])
        ext_id = str(row["external_applicant_id"])
        non_selected_ext_ids.append(ext_id)
        if reject_below_cutoff:
            target_decision_app_ids.append(app_id)
            if not is_valid_email(row.get("email")):
                missing_email_ext_ids.append(ext_id)
        record_candidate_decision(
            db,
            application_id=app_id,
            job_id=job_id,
            decision_status=below_status,
            decision_reason=below_reason,
            decided_by=decided_by,
        )

    draft_summary = generate_drafts_for_decided_candidates(
        db,
        job_id=job_id,
        rubric_id=rubric_id,
        application_ids=target_decision_app_ids,
        regenerate=True,
        api_key=api_key,
        model=model,
        llm=llm,
    )

    approved_drafts: list[EmailDraftRecord] = []
    for draft in draft_summary.drafts:
        approved_drafts.append(
            approve_email_draft(db, draft_id=draft.id, approved_by=decided_by)
        )

    dispatch_summary = dispatch_approved_emails(
        db,
        job_id=job_id,
        draft_ids=[d.id for d in approved_drafts],
        delivery_mode=delivery_mode,
        hr_confirmed=hr_confirmed,
        dispatched_by=decided_by,
        config=config,
        smtp_factory=smtp_factory,
    )

    return ScoreBasedOutreachSummary(
        job_id=job_id,
        min_score=float(min_score),
        max_count=max_count,
        reject_below_cutoff=reject_below_cutoff,
        selected_applicant_ids=selected_ext_ids,
        selected_application_ids=selected_app_ids,
        non_selected_applicant_ids=non_selected_ext_ids,
        missing_email_applicant_ids=missing_email_ext_ids,
        draft_summary=draft_summary,
        approved_drafts=approved_drafts,
        dispatch_summary=dispatch_summary,
    )
