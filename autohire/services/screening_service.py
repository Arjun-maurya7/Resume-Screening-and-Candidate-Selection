"""Batch RAG candidate screening service combining Agent 2, deterministic scoring, and SQLite."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from autohire.agents.candidate_screener import screen_candidate_evidence
from autohire.config import load_config
from autohire.db import AutoHireDatabase
from autohire.ingestion.pipeline import applications_to_dataframe
from autohire.rag.indexer import build_faiss_index
from autohire.rag.retriever_adapter import retrieve_candidate_evidence
from autohire.schemas import CandidateScorecard, RAGMode, RetrievalBatchResult
from autohire.scoring import calculate_candidate_score
from autohire.services.rubric_service import require_approved_rubric


class ScreeningBatchSummary(BaseModel):
    """Summary returned after batch candidate screening."""

    job_id: int
    rubric_id: int
    rag_mode: RAGMode
    total_candidates: int = Field(ge=0)
    screened_count: int = Field(ge=0)
    failed_count: int = Field(default=0, ge=0)
    scorecards: list[CandidateScorecard] = Field(default_factory=list)
    criterion_breakdowns: dict[str, dict[str, str]] = Field(default_factory=dict)
    errors: dict[str, str] = Field(default_factory=dict)


def run_candidate_screening(
    db: AutoHireDatabase,
    *,
    job_id: int,
    rubric_id: int | None = None,
    vectorstore: Any | None = None,
    applications_df: pd.DataFrame | None = None,
    application_ids: list[int] | None = None,
    rag_mode: RAGMode = "RAG Fusion",
    top_k_candidates: int | None = None,
    chunks_per_candidate: int = 3,
    screener_llm: Any | None = None,
    fusion_llm: Any | None = None,
    api_key: str | None = None,
    model: str | None = None,
    retrieval_result: RetrievalBatchResult | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> ScreeningBatchSummary:
    """Screen candidates against an approved rubric, compute Python scores, and persist results."""
    approved_rubric = require_approved_rubric(db, job_id, rubric_id=rubric_id)

    app_rows = db.list_applications(job_id=job_id)
    if application_ids is not None:
        target_set = set(application_ids)
        app_rows = [row for row in app_rows if row["id"] in target_set]
    if not app_rows:
        raise ValueError(f"No ingested applications found for job_id={job_id}.")

    app_id_by_external = {
        str(row["external_applicant_id"]).strip(): int(row["id"]) for row in app_rows
    }

    if retrieval_result is None:
        resolved_df = (
            applications_df
            if applications_df is not None
            else applications_to_dataframe(app_rows)
        )
        if vectorstore is None:
            vectorstore, resolved_df = build_faiss_index(app_rows, db=db)

        retrieval_result = retrieve_candidate_evidence(
            vectorstore,
            resolved_df,
            approved_rubric,
            rag_mode=rag_mode,
            top_k_candidates=top_k_candidates,
            chunks_per_candidate=chunks_per_candidate,
            api_key=api_key,
            model=model,
            llm=fusion_llm,
        )

    config = load_config()
    resolved_model = (model or config.openai_model).strip() or "gpt-4o-mini"

    scorecards: list[CandidateScorecard] = []
    criterion_breakdowns: dict[str, dict[str, str]] = {}
    errors: dict[str, str] = {}
    total = len(retrieval_result.candidates)

    for idx, bundle in enumerate(retrieval_result.candidates, start=1):
        ext_id = bundle.external_applicant_id
        app_id = bundle.application_id or app_id_by_external.get(ext_id)
        if app_id is None:
            errors[ext_id] = f"Application ID could not be resolved in SQLite for '{ext_id}'."
            continue

        try:
            assessment = screen_candidate_evidence(
                approved_rubric,
                bundle,
                api_key=api_key,
                model=resolved_model,
                llm=screener_llm,
            )
            scoring_result = calculate_candidate_score(
                approved_rubric,
                assessment,
                bundle.full_resume_text,
                application_id=app_id,
                job_id=job_id,
                rubric_id=approved_rubric.id,
                rag_mode=rag_mode,
                llm_model=resolved_model,
                external_applicant_id=ext_id,
                retrieval_rrf_score=bundle.rrf_score,
            )
            db.upsert_screening_result(scoring_result.scorecard)
            scorecards.append(scoring_result.scorecard)
            criterion_breakdowns[ext_id] = scoring_result.criterion_explanations
        except Exception as exc:
            errors[ext_id] = str(exc)
        finally:
            if progress_callback is not None:
                progress_callback(idx, total, ext_id)

    scorecards.sort(key=lambda item: (-item.total_score, item.application_id))

    return ScreeningBatchSummary(
        job_id=job_id,
        rubric_id=approved_rubric.id,
        rag_mode=rag_mode,
        total_candidates=total,
        screened_count=len(scorecards),
        failed_count=len(errors),
        scorecards=scorecards,
        criterion_breakdowns=criterion_breakdowns,
        errors=errors,
    )
