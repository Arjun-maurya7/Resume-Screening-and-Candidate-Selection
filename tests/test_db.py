"""Stage 1 unit & integration tests for config, Pydantic v2 schemas, and SQLite DB layer."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from autohire.config import load_config
from autohire.db import AutoHireDatabase
from autohire.schemas import (
    ApplicantRecord,
    CandidateDecisionInput,
    CandidateEvidenceAssessment,
    CandidateScorecard,
    DispatchResult,
    EmailDraftSchema,
    JDRubric,
    SkillEvidence,
)


def _sample_rubric() -> JDRubric:
    return JDRubric(
        job_title="Python Backend Developer",
        must_have_skills=["Python", "FastAPI", "SQL", "python"],
        nice_to_have_skills=["Docker", "FastAPI", "AWS"],
        min_years_experience=2.0,
        required_qualifications=["B.S. in Computer Science"],
        evaluation_criteria=["Production API delivery"],
    )


def test_config_defaults_and_overrides(tmp_path: Path) -> None:
    cfg = load_config(
        {
            "OPENAI_API_KEY": "",
            "EMAIL_MODE": "INVALID_VALUE",
            "SMTP_EMAIL": "",
            "SMTP_PASSWORD": "",
            "SQLITE_DB_PATH": ":memory:",
        }
    )
    assert cfg.email_mode == "DRY_RUN"
    assert cfg.rag_mode_default == "RAG Fusion"
    assert cfg.sqlite_db_path == Path(":memory:")
    assert cfg.smtp_configured is False

    smtp_cfg = load_config(
        {
            "EMAIL_MODE": "smtp",
            "SMTP_EMAIL": "hr@example.com",
            "SMTP_PASSWORD": "app-password-placeholder",
            "SQLITE_DB_PATH": str(tmp_path / "custom.db"),
        }
    )
    assert smtp_cfg.email_mode == "SMTP"
    assert smtp_cfg.smtp_configured is True
    assert smtp_cfg.sqlite_db_path == tmp_path / "custom.db"


def test_schemas_validation_and_strict_assessment() -> None:
    record = ApplicantRecord(
        external_applicant_id=" APP-101 ",
        full_name=" Ada Lovelace ",
        email=" ADA@EXAMPLE.COM ",
        resume_text="Experienced Python and FastAPI backend engineer.",
    )
    assert record.external_applicant_id == "APP-101"
    assert record.full_name == "Ada Lovelace"
    assert record.email == "ada@example.com"
    assert record.has_valid_email is True
    assert len(record.resume_sha256) == 64

    rubric = _sample_rubric()
    assert rubric.must_have_skills == ["Python", "FastAPI", "SQL"]
    assert rubric.nice_to_have_skills == ["Docker", "AWS"]

    with pytest.raises(ValidationError):
        JDRubric(job_title="Empty", must_have_skills=["  "])

    with pytest.raises(ValidationError):
        CandidateEvidenceAssessment(
            applicant_id="APP-101",
            experience_assessment="3 years Python",
            project_relevance="Built REST APIs",
            education_assessment="BS CS",
            evaluation_explanation="Strong fit",
            review_recommendation="STRONG_FIT",
            total_score=95.0,  # type: ignore[call-arg]
        )


def test_db_schema_tables_indexes_and_foreign_keys(tmp_path: Path) -> None:
    db_file = tmp_path / "autohire.db"
    db = AutoHireDatabase(db_file)
    try:
        tables = db.list_tables()
        assert tables == [
            "applications",
            "candidate_decisions",
            "candidates",
            "email_dispatch_logs",
            "email_drafts",
            "jd_rubrics",
            "job_descriptions",
            "screening_results",
            "workflow_executions",
        ]
        indexes = db.list_indexes()
        assert "idx_active_decision" in indexes
        assert "idx_prevent_duplicate_smtp" in indexes

        with db.connection() as conn:
            fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1
    finally:
        db.close()


def test_candidate_application_dedup_and_no_pii_duplication() -> None:
    db = AutoHireDatabase(":memory:")
    try:
        rec1 = ApplicantRecord(
            external_applicant_id="APP-1",
            full_name="Grace Hopper",
            email="grace@example.com",
            applied_role="Backend Developer",
            resume_text="Built compilers and distributed backend systems in Python.",
        )
        c1, a1, created1 = db.upsert_candidate_and_application(rec1)
        assert created1 is True

        # Exact duplicate resume text for same candidate is skipped
        c1_dup, a1_dup, created_dup = db.upsert_candidate_and_application(rec1)
        assert created_dup is False
        assert (c1_dup, a1_dup) == (c1, a1)

        # Updated resume for same candidate reuses candidate row without duplicating PII
        rec2 = ApplicantRecord(
            external_applicant_id="APP-1",
            full_name=None,
            email=None,
            applied_role="Senior Backend Developer",
            resume_text="Built compilers, FastAPI microservices, and SQL pipelines.",
        )
        c1_second, a2, created2 = db.upsert_candidate_and_application(rec2)
        assert created2 is True
        assert c1_second == c1
        assert a2 != a1

        fetched = db.get_application(a2)
        assert fetched is not None
        assert fetched["full_name"] == "Grace Hopper"
        assert fetched["email"] == "grace@example.com"
        assert len(db.list_applications()) == 2
    finally:
        db.close()


def test_rubric_approval_scoring_leaderboard_and_decisions(tmp_path: Path) -> None:
    db_path = tmp_path / "persisted.db"
    db = AutoHireDatabase(db_path)
    try:
        job_id = db.create_job_description(
            "Python Backend Developer",
            "Looking for Python, FastAPI, and SQL experience with 2+ years.",
        )
        draft_rubric = db.save_jd_rubric(job_id, _sample_rubric(), approval_status="DRAFT")
        assert draft_rubric.approval_status == "DRAFT"
        assert db.get_active_approved_rubric(job_id) is None

        edited = JDRubric(
            job_title="Senior Python Backend Developer",
            must_have_skills=["Python", "FastAPI", "PostgreSQL"],
            nice_to_have_skills=["Docker"],
            min_years_experience=3.0,
        )
        approved = db.approve_jd_rubric(draft_rubric.id, edited_rubric=edited, approved_by="alice_hr")
        assert approved.approval_status == "APPROVED"
        assert approved.approved_by == "alice_hr"
        assert approved.approved_at is not None
        assert approved.must_have_skills == ["Python", "FastAPI", "PostgreSQL"]

        rec_a = ApplicantRecord(
            external_applicant_id="APP-A",
            full_name="Alice",
            email="alice@example.com",
            resume_text="Python FastAPI PostgreSQL Docker 4 years experience.",
        )
        rec_b = ApplicantRecord(
            external_applicant_id="APP-B",
            full_name="Bob",
            email="bob@example.com",
            resume_text="Python developer with 1 year experience.",
        )
        _, app_a, _ = db.upsert_candidate_and_application(rec_a, job_id=job_id)
        _, app_b, _ = db.upsert_candidate_and_application(rec_b, job_id=job_id)

        db.upsert_screening_result(
            CandidateScorecard(
                application_id=app_b,
                external_applicant_id="APP-B",
                job_id=job_id,
                rubric_id=approved.id,
                rag_mode="RAG Fusion",
                retrieval_rrf_score=0.032,
                total_score=45.0,
                skill_score=20.0,
                experience_score=10.0,
                project_score=10.0,
                education_score=5.0,
                matched_skills=[SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="Python developer")],
                missing_skills=["FastAPI", "PostgreSQL"],
                supporting_evidence=["Python developer with 1 year experience."],
                experience_assessment="1 year",
                project_relevance="Low",
                education_assessment="Partial",
                evaluation_explanation="Partial fit",
                review_recommendation="POTENTIAL_FIT",
                llm_model="gpt-4o-mini",
            )
        )
        db.upsert_screening_result(
            CandidateScorecard(
                application_id=app_a,
                external_applicant_id="APP-A",
                job_id=job_id,
                rubric_id=approved.id,
                rag_mode="RAG Fusion",
                retrieval_rrf_score=0.055,
                total_score=92.5,
                skill_score=50.0,
                experience_score=24.0,
                project_score=10.0,
                education_score=8.5,
                matched_skills=[
                    SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="Python FastAPI PostgreSQL")
                ],
                missing_skills=[],
                supporting_evidence=["Python FastAPI PostgreSQL Docker 4 years experience."],
                experience_assessment="4 years backend",
                project_relevance="Moderate",
                education_assessment="Meets",
                evaluation_explanation="Strong fit",
                review_recommendation="STRONG_FIT",
                llm_model="gpt-4o-mini",
            )
        )

        board = db.get_leaderboard(job_id)
        assert [row["external_applicant_id"] for row in board] == ["APP-A", "APP-B"]
        assert all(row["hr_status"] == "PENDING_REVIEW" for row in board)

        # Record sequential decisions for APP-A: ON_HOLD -> ACCEPTED
        d1 = db.record_decision(
            CandidateDecisionInput(
                application_id=app_a,
                job_id=job_id,
                decision_status="ON_HOLD",
                decision_reason="Wait for second panelist",
            )
        )
        assert d1.previous_status == "PENDING_REVIEW"

        # ON_HOLD candidate cannot have offer/rejection draft created
        with pytest.raises(ValueError, match="ON_HOLD"):
            db.create_email_draft(
                application_id=app_a,
                job_id=job_id,
                decision_id=d1.id,
                recipient_email="alice@example.com",
                draft=EmailDraftSchema(
                    email_type="OFFER_NEXT_STEPS",
                    subject="Next steps",
                    body_text="Hello Alice",
                ),
            )

        d2 = db.record_decision(
            CandidateDecisionInput(
                application_id=app_a,
                job_id=job_id,
                decision_status="ACCEPTED",
                decision_reason="Approved by panel",
            )
        )
        assert d2.previous_status == "ON_HOLD"
        history = db.list_decision_history(job_id=job_id, application_id=app_a)
        assert len(history) == 2
        assert sum(row["is_active"] for row in history) == 1

        draft = db.create_email_draft(
            application_id=app_a,
            job_id=job_id,
            decision_id=d2.id,
            recipient_email="alice@example.com",
            draft=EmailDraftSchema(
                email_type="OFFER_NEXT_STEPS",
                subject="Interview Next Steps - Senior Python Backend Developer",
                body_text="Hi Alice, congratulations on advancing to the next stage.",
            ),
        )
        approved_draft = db.update_email_draft(
            draft.id,
            subject=draft.subject,
            body_text=draft.body_text + "\nBest, AutoHire AI Team",
            approval_status="APPROVED",
            approved_by="alice_hr",
        )
        assert approved_draft.is_edited is True
        assert approved_draft.approval_status == "APPROVED"

        # Changing decision to REJECTED supersedes the stale unsent OFFER draft
        db.record_decision(
            CandidateDecisionInput(
                application_id=app_a,
                job_id=job_id,
                decision_status="REJECTED",
                decision_reason="Position filled",
            )
        )
        refreshed_draft = db.get_email_draft(draft.id)
        assert refreshed_draft is not None
        assert refreshed_draft.approval_status == "SUPERSEDED"
    finally:
        db.close()

    # Reopen file-backed SQLite to confirm durability across restarts (AC-NFR-02)
    reopened = AutoHireDatabase(db_path)
    try:
        board_after_restart = reopened.get_leaderboard(job_id)
        assert len(board_after_restart) == 2
        assert board_after_restart[0]["hr_status"] == "REJECTED"
    finally:
        reopened.close()


def test_dispatch_duplicate_smtp_guard_and_dry_run_logs() -> None:
    db = AutoHireDatabase(":memory:")
    try:
        job_id = db.create_job_description("Data Engineer", "SQL and Python ETL pipelines.")
        _, app_id, _ = db.upsert_candidate_and_application(
            ApplicantRecord(
                external_applicant_id="APP-DE-1",
                full_name="Linus",
                email="linus@example.com",
                resume_text="10 years Python and SQL infrastructure experience.",
            ),
            job_id=job_id,
        )
        decision = db.record_decision(
            CandidateDecisionInput(application_id=app_id, job_id=job_id, decision_status="ACCEPTED")
        )
        draft = db.create_email_draft(
            application_id=app_id,
            job_id=job_id,
            decision_id=decision.id,
            recipient_email="linus@example.com",
            draft=EmailDraftSchema(
                email_type="OFFER_NEXT_STEPS",
                subject="Next Steps",
                body_text="Congrats!",
            ),
        )

        # Multiple DRY_RUN logs allowed
        for _ in range(2):
            db.log_email_dispatch(
                DispatchResult(
                    draft_id=draft.id,
                    application_id=app_id,
                    job_id=job_id,
                    recipient_email="linus@example.com",
                    email_type="OFFER_NEXT_STEPS",
                    delivery_mode="DRY_RUN",
                    dispatch_status="SIMULATED_SENT",
                )
            )
        assert len(db.list_dispatch_logs(job_id=job_id, delivery_mode="DRY_RUN")) == 2

        # First real SMTP SENT succeeds; second is blocked by SQLite partial unique index
        db.log_email_dispatch(
            DispatchResult(
                draft_id=draft.id,
                application_id=app_id,
                job_id=job_id,
                recipient_email="linus@example.com",
                email_type="OFFER_NEXT_STEPS",
                delivery_mode="SMTP",
                dispatch_status="SENT",
                smtp_response="250 2.0.0 OK",
            )
        )
        assert db.has_sent_smtp_email(app_id, job_id, "OFFER_NEXT_STEPS") is True

        with pytest.raises(sqlite3.IntegrityError):
            db.log_email_dispatch(
                DispatchResult(
                    draft_id=draft.id,
                    application_id=app_id,
                    job_id=job_id,
                    recipient_email="linus@example.com",
                    email_type="OFFER_NEXT_STEPS",
                    delivery_mode="SMTP",
                    dispatch_status="SENT",
                )
            )
    finally:
        db.close()
