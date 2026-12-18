"""Stage 7 demo-readiness and interview presentation verification tests."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autohire.config import PROJECT_ROOT
from autohire.db import AutoHireDatabase
from autohire.demo_assets.offline_mocks import (
    OfflineMockCommunicatorLLM,
    OfflineMockFusionLLM,
    OfflineMockRubricLLM,
    load_python_backend_jd,
    load_synthetic_csv_bytes,
    make_offline_screener_for_rubric,
)
from autohire.email_dispatcher import dispatch_approved_emails
from autohire.graph import run_autohire_workflow
from autohire.ingestion import ingest_csv, persist_applications
from autohire.rag import build_faiss_index
from autohire.services.decision_service import record_candidate_decision
from autohire.services.rubric_service import (
    RubricNotApprovedError,
    approve_jd_rubric,
    create_and_extract_rubric,
    require_approved_rubric,
)


def _communicator_mapping_adapter() -> Any:
    """Adapt OfflineMockCommunicatorLLM so communicator.py's Mapping fallback invokes cleanly."""
    inner = OfflineMockCommunicatorLLM()

    def _call(ctx_or_messages: Any) -> Any:
        if not isinstance(ctx_or_messages, Mapping):
            raise TypeError("OfflineMockCommunicatorLLM expects a context Mapping")
        return inner(ctx_or_messages)

    return _call


def test_synthetic_assets_validity_and_no_pii() -> None:
    """Verify >=5 fictional @example.com candidates covering diverse profiles and clean JD loading."""
    csv_bytes = load_synthetic_csv_bytes()
    jd_text = load_python_backend_jd()

    assert len(jd_text.strip()) >= 100
    assert "Python Backend Developer" in jd_text
    assert "FastAPI" in jd_text

    report = ingest_csv(csv_bytes, filename="synthetic_candidates.csv")
    assert report.total_rows >= 5
    assert report.total_rows == 6
    assert report.ingested_count == 6
    assert report.missing_email_count == 0

    ids = [rec.external_applicant_id for rec in report.records]
    assert ids == ["SYN-001", "SYN-002", "SYN-003", "SYN-004", "SYN-005", "SYN-006"]

    for rec in report.records:
        assert rec.email is not None
        assert rec.email.endswith("@example.com")
        assert "[SYNTHETIC DEMO RESUME]" in rec.resume_text

    resumes_by_id = {rec.external_applicant_id: rec.resume_text for rec in report.records}
    # Strong, partial, weak/non-backend, and insufficient-info profile checks
    assert "FastAPI" in resumes_by_id["SYN-001"] and "AWS ECS" in resumes_by_id["SYN-001"]
    assert "No FastAPI" in resumes_by_id["SYN-003"]
    assert "Brand & Visual Designer" in resumes_by_id["SYN-005"]
    assert "not specified in this resume" in resumes_by_id["SYN-006"]

    rubric = OfflineMockRubricLLM().invoke(jd_text)
    assert rubric.job_title == "Python Backend Developer"
    assert rubric.must_have_skills == ["Python", "FastAPI", "SQL", "REST APIs"]
    assert rubric.nice_to_have_skills == ["PostgreSQL", "Docker", "AWS"]
    assert rubric.min_years_experience == 2.0


def test_offline_end_to_end_demo_real_faiss_sqlite_langgraph(monkeypatch) -> None:  # noqa: ANN001
    """Execute full offline pipeline with zero API keys: real all-MiniLM-L6-v2 FAISS + SQLite + LangGraph."""
    monkeypatch.setenv("OPENAI_API_KEY", "")

    db = AutoHireDatabase(":memory:")
    try:
        csv_bytes = load_synthetic_csv_bytes()
        jd_text = load_python_backend_jd()

        report = persist_applications(db, ingest_csv(csv_bytes, filename="synthetic_candidates.csv"))
        assert report.ingested_count == 6
        assert report.skipped_duplicates == 0

        vectorstore, apps_df = build_faiss_index(report.records, db=db)

        draft_rubric = create_and_extract_rubric(db, jd_text, llm=OfflineMockRubricLLM())
        assert draft_rubric.approval_status == "DRAFT"

        try:
            require_approved_rubric(db, draft_rubric.job_id, draft_rubric.id)
            raise AssertionError("Expected RubricNotApprovedError before HR approval")
        except RubricNotApprovedError:
            pass

        approved_rubric = approve_jd_rubric(db, draft_rubric.id, approved_by="hr_lead")
        assert approved_rubric.approval_status == "APPROVED"

        screener = make_offline_screener_for_rubric(approved_rubric)
        pass1 = run_autohire_workflow(
            db,
            job_id=approved_rubric.job_id,
            rubric_id=approved_rubric.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=screener,
            fusion_llm=OfflineMockFusionLLM(),
            thread_id="demo-readiness-pass1",
        )

        scorecards = pass1["scorecards"]
        assert len(scorecards) == 6
        assert pass1["generated_draft_ids"] == []
        assert pass1["audit_log_count"] == 0

        ranked_ids = [sc["external_applicant_id"] for sc in scorecards]
        assert ranked_ids == ["SYN-001", "SYN-002", "SYN-003", "SYN-004", "SYN-006", "SYN-005"]

        by_id = {sc["external_applicant_id"]: sc for sc in scorecards}
        assert by_id["SYN-001"]["total_score"] == 98.5
        assert by_id["SYN-001"]["skill_score"] == 50.0
        assert by_id["SYN-001"]["experience_score"] == 25.0
        assert by_id["SYN-001"]["project_score"] == 15.0
        assert by_id["SYN-001"]["education_score"] == 8.5

        assert by_id["SYN-002"]["total_score"] == 85.83
        assert by_id["SYN-003"]["total_score"] == 81.17
        assert by_id["SYN-003"]["review_recommendation"] == "MODERATE_FIT"
        assert "REST APIs (Unverified in Resume)" in by_id["SYN-003"]["missing_skills"]
        assert "Docker (Unverified in Resume)" in by_id["SYN-003"]["missing_skills"]

        assert by_id["SYN-004"]["total_score"] == 45.5
        assert by_id["SYN-006"]["total_score"] == 24.0
        assert by_id["SYN-006"]["project_score"] == 0.0

        assert by_id["SYN-005"]["total_score"] == 10.0
        assert by_id["SYN-005"]["skill_score"] == 0.0
        assert len(by_id["SYN-005"]["matched_skills"]) == 0
        assert by_id["SYN-005"]["review_recommendation"] == "LOW_EVIDENCE_FIT"

        assert (
            by_id["SYN-001"]["total_score"]
            > by_id["SYN-003"]["total_score"]
            > by_id["SYN-006"]["total_score"]
            > by_id["SYN-005"]["total_score"]
        )

        # Record HR decisions (ON_HOLD for SYN-003 and SYN-004)
        app_by_ext = {sc["external_applicant_id"]: int(sc["application_id"]) for sc in scorecards}
        record_candidate_decision(db, application_id=app_by_ext["SYN-001"], job_id=approved_rubric.job_id, decision_status="ACCEPTED")
        record_candidate_decision(db, application_id=app_by_ext["SYN-002"], job_id=approved_rubric.job_id, decision_status="ACCEPTED")
        record_candidate_decision(db, application_id=app_by_ext["SYN-003"], job_id=approved_rubric.job_id, decision_status="ON_HOLD")
        record_candidate_decision(db, application_id=app_by_ext["SYN-004"], job_id=approved_rubric.job_id, decision_status="ON_HOLD")
        record_candidate_decision(db, application_id=app_by_ext["SYN-005"], job_id=approved_rubric.job_id, decision_status="REJECTED")
        record_candidate_decision(db, application_id=app_by_ext["SYN-006"], job_id=approved_rubric.job_id, decision_status="REJECTED")

        pass2 = run_autohire_workflow(
            db,
            job_id=approved_rubric.job_id,
            rubric_id=approved_rubric.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=screener,
            fusion_llm=OfflineMockFusionLLM(),
            communicator_llm=_communicator_mapping_adapter(),
            auto_approve_for_demo=True,
            hr_confirmed=True,
            delivery_mode="DRY_RUN",
            thread_id="demo-readiness-pass2",
        )

        assert len(pass2["generated_draft_ids"]) == 4
        assert pass2["dispatch_summary"]["delivery_mode"] == "DRY_RUN"
        assert pass2["dispatch_summary"]["sent_count"] == 4
        assert pass2["dispatch_summary"]["failed_count"] == 0
        assert pass2["audit_log_count"] == 4

        audit_rows = list(csv.DictReader(io.StringIO(pass2["audit_csv_bytes"].decode("utf-8"))))
        assert len(audit_rows) == 4
        assert {r["external_applicant_id"] for r in audit_rows} == {"SYN-001", "SYN-002", "SYN-005", "SYN-006"}
        assert "SYN-003" not in {r["external_applicant_id"] for r in audit_rows}
        assert "SYN-004" not in {r["external_applicant_id"] for r in audit_rows}
        assert all(r["delivery_mode"] == "DRY_RUN" and r["dispatch_status"] == "SIMULATED_SENT" for r in audit_rows)
    finally:
        db.close()


def test_demo_repeatability_idempotency_dedup_and_duplicate_dispatch() -> None:
    """Verify re-ingestion skips all 6 duplicates and re-dispatch blocks duplicate DRY_RUN sends."""
    db = AutoHireDatabase(":memory:")
    try:
        csv_bytes = load_synthetic_csv_bytes()
        jd_text = load_python_backend_jd()

        first_ingest = persist_applications(db, ingest_csv(csv_bytes, filename="synthetic_candidates.csv"))
        assert first_ingest.ingested_count == 6
        assert first_ingest.skipped_duplicates == 0

        # Re-ingest identical dataset -> 6 duplicates skipped, 0 new rows
        reingest = persist_applications(db, ingest_csv(csv_bytes, filename="synthetic_candidates.csv"))
        assert reingest.ingested_count == 0
        assert reingest.skipped_duplicates == 6
        assert len(db.list_applications()) == 6

        vectorstore, apps_df = build_faiss_index(first_ingest.records, db=db)
        draft_rubric = create_and_extract_rubric(db, jd_text, llm=OfflineMockRubricLLM())
        approved = approve_jd_rubric(db, draft_rubric.id, approved_by="hr_lead")
        screener = make_offline_screener_for_rubric(approved)

        pass1 = run_autohire_workflow(
            db,
            job_id=approved.job_id,
            rubric_id=approved.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=screener,
            fusion_llm=OfflineMockFusionLLM(),
            thread_id="repeatability-pass1",
        )
        app_by_ext = {sc["external_applicant_id"]: int(sc["application_id"]) for sc in pass1["scorecards"]}
        record_candidate_decision(db, application_id=app_by_ext["SYN-001"], job_id=approved.job_id, decision_status="ACCEPTED")
        record_candidate_decision(db, application_id=app_by_ext["SYN-003"], job_id=approved.job_id, decision_status="ON_HOLD")
        record_candidate_decision(db, application_id=app_by_ext["SYN-005"], job_id=approved.job_id, decision_status="REJECTED")

        pass2 = run_autohire_workflow(
            db,
            job_id=approved.job_id,
            rubric_id=approved.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=screener,
            fusion_llm=OfflineMockFusionLLM(),
            communicator_llm=_communicator_mapping_adapter(),
            auto_approve_for_demo=True,
            hr_confirmed=True,
            delivery_mode="DRY_RUN",
            thread_id="repeatability-pass2",
        )
        assert pass2["dispatch_summary"]["sent_count"] == 2
        assert len(db.list_dispatch_logs(job_id=approved.job_id, dispatch_status="SIMULATED_SENT")) == 2

        # Re-dispatching the same approved drafts must block duplicates with 0 extra SIMULATED_SENT logs
        dup_dispatch = dispatch_approved_emails(
            db,
            job_id=approved.job_id,
            draft_ids=pass2["approved_draft_ids"],
            delivery_mode="DRY_RUN",
            hr_confirmed=True,
        )
        assert dup_dispatch.sent_count == 0
        assert dup_dispatch.blocked_duplicate_count == 2
        assert [res.dispatch_status for res in dup_dispatch.results] == ["BLOCKED_DUPLICATE", "BLOCKED_DUPLICATE"]
        assert len(db.list_dispatch_logs(job_id=approved.job_id, dispatch_status="SIMULATED_SENT")) == 2
        assert len(db.list_dispatch_logs(job_id=approved.job_id, dispatch_status="BLOCKED_DUPLICATE")) == 2
    finally:
        db.close()


def test_presentation_and_interview_docs_exist_and_complete() -> None:
    """Verify all 4 presentation/interview artifacts exist, are non-empty, and contain key sections."""
    required_files = [
        PROJECT_ROOT / "DEMO_GUIDE.md",
        PROJECT_ROOT / "INTERVIEW_NOTES.md",
        PROJECT_ROOT / "ARCHITECTURE_DIAGRAM.md",
        PROJECT_ROOT / "AutoHire_AI_Presentation.md",
    ]
    for path in required_files:
        assert path.is_file(), f"Missing deliverable: {path}"
        assert path.stat().st_size > 1000, f"Deliverable unexpectedly short: {path}"

    demo_guide = (PROJECT_ROOT / "DEMO_GUIDE.md").read_text(encoding="utf-8")
    for step_num in range(1, 11):
        assert f"Step {step_num}" in demo_guide
    for marker in (
        "python -m autohire.graph --demo",
        "streamlit run app.py",
        "SYN-001",
        "SYN-006",
        "@example.com",
        "DRY_RUN",
        "50/25/15/10",
        "BLOCKED_DUPLICATE",
    ):
        assert marker in demo_guide

    interview_notes = (PROJECT_ROOT / "INTERVIEW_NOTES.md").read_text(encoding="utf-8")
    for marker in (
        "AutoHireRAGRetriever",
        "RAG Fusion",
        "all-MiniLM-L6-v2",
        "JDRubricExtractor",
        "RAGCandidateScreener",
        "PersonalizedCommunicator",
        "StateGraph",
        "idx_active_decision",
        "idx_prevent_duplicate_smtp",
        "ON_HOLD",
        "DRY_RUN",
    ):
        assert marker in interview_notes

    arch_diagrams = (PROJECT_ROOT / "ARCHITECTURE_DIAGRAM.md").read_text(encoding="utf-8")
    mermaid_blocks = re.findall(r"```mermaid\s*(.*?)```", arch_diagrams, flags=re.DOTALL)
    assert len(mermaid_blocks) == 3
    for block in mermaid_blocks:
        assert not re.search(r"<[a-zA-Z/][^>]*>", block), "HTML tags are prohibited in Mermaid labels"
    for node_marker in (
        "AutoHireRAGRetriever",
        "retrieve_evidence",
        "candidate_screening",
        "python_scoring",
        "check_decisions",
        "skip_communication",
        "generate_drafts",
        "dispatch_dry_run",
        "delivery_audit",
    ):
        assert node_marker in arch_diagrams

    presentation = (PROJECT_ROOT / "AutoHire_AI_Presentation.md").read_text(encoding="utf-8")
    for slide_num in range(1, 7):
        assert f"Slide {slide_num}:" in presentation
    for marker in ("98.5", "85.83", "81.17", "45.5", "24.0", "10.0", "DRY_RUN", "OPENAI_API_KEY"):
        assert marker in presentation
