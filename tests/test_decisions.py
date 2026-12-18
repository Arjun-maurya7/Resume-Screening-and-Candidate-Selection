"""Stage 4 tests: HR decision persistence, audit history, leaderboard filters, and stale draft invalidation."""

from __future__ import annotations

import pytest

from autohire.db import AutoHireDatabase
from autohire.schemas import ApplicantRecord, CandidateScorecard, EmailDraftSchema, JDRubric, SkillEvidence
from autohire.services.decision_service import (
    get_active_candidate_decision,
    get_candidate_leaderboard,
    get_decision_history,
    record_candidate_decision,
)


def test_decisions_leaderboard_filtering_and_draft_invalidation() -> None:
    db = AutoHireDatabase(":memory:")
    try:
        job_id = db.create_job_description("Backend Engineer", "Python and FastAPI backend services.")
        rubric = db.save_jd_rubric(
            job_id,
            JDRubric(job_title="Backend Engineer", must_have_skills=["Python", "FastAPI"]),
            approval_status="APPROVED",
        )

        _, app1, _ = db.upsert_candidate_and_application(
            ApplicantRecord(
                external_applicant_id="APP-1",
                full_name="Alice",
                email="alice@example.com",
                resume_text="Python FastAPI developer",
            ),
            job_id=job_id,
        )
        _, app2, _ = db.upsert_candidate_and_application(
            ApplicantRecord(
                external_applicant_id="APP-2",
                full_name="Bob",
                email="bob@example.com",
                resume_text="Python developer",
            ),
            job_id=job_id,
        )

        db.upsert_screening_result(
            CandidateScorecard(
                application_id=app1,
                external_applicant_id="APP-1",
                job_id=job_id,
                rubric_id=rubric.id,
                rag_mode="RAG Fusion",
                total_score=91.0,
                skill_score=50.0,
                experience_score=20.0,
                project_score=11.0,
                education_score=10.0,
                matched_skills=[SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="Python FastAPI")],
                missing_skills=[],
                supporting_evidence=["Python FastAPI developer"],
                experience_assessment="3 yrs",
                project_relevance="High",
                education_assessment="Meets",
                evaluation_explanation="Strong fit",
                review_recommendation="STRONG_FIT",
                llm_model="gpt-4o-mini",
            )
        )
        db.upsert_screening_result(
            CandidateScorecard(
                application_id=app2,
                external_applicant_id="APP-2",
                job_id=job_id,
                rubric_id=rubric.id,
                rag_mode="RAG Fusion",
                total_score=52.0,
                skill_score=25.0,
                experience_score=12.0,
                project_score=5.0,
                education_score=10.0,
                matched_skills=[],
                missing_skills=["FastAPI (Unverified in Resume)"],
                supporting_evidence=[],
                experience_assessment="1 yr",
                project_relevance="Low",
                education_assessment="Meets",
                evaluation_explanation="Partial fit",
                review_recommendation="POTENTIAL_FIT",
                llm_model="gpt-4o-mini",
            )
        )

        # Before HR decisions, neither candidate is auto-rejected or auto-accepted
        initial = get_candidate_leaderboard(db, job_id)
        assert [r["hr_status"] for r in initial] == ["PENDING_REVIEW", "PENDING_REVIEW"]

        with pytest.raises(ValueError, match="Invalid HR decision"):
            record_candidate_decision(db, application_id=app1, job_id=job_id, decision_status="AUTO_HIRED")

        dec_accept = record_candidate_decision(
            db,
            application_id=app1,
            job_id=job_id,
            decision_status="ACCEPTED",
            decision_reason="Strong interview readiness",
            decided_by="recruiter_1",
        )
        dec_reject = record_candidate_decision(
            db,
            application_id=app2,
            job_id=job_id,
            decision_status="REJECTED",
            decision_reason="Missing FastAPI depth",
            decided_by="recruiter_1",
        )
        assert dec_accept.decision_status == "ACCEPTED"
        assert dec_reject.decision_status == "REJECTED"

        # Create & approve an offer draft for APP-1, then change decision to ON_HOLD -> draft becomes SUPERSEDED
        draft = db.create_email_draft(
            application_id=app1,
            job_id=job_id,
            decision_id=dec_accept.id,
            recipient_email="alice@example.com",
            draft=EmailDraftSchema(
                email_type="OFFER_NEXT_STEPS",
                subject="Next Steps",
                body_text="Hello Alice!",
            ),
        )
        db.update_email_draft(draft.id, draft.subject, draft.body_text, approval_status="APPROVED", approved_by="hr")

        dec_hold = record_candidate_decision(
            db,
            application_id=app1,
            job_id=job_id,
            decision_status="ON_HOLD",
            decision_reason="Re-evaluating headcount",
        )
        assert dec_hold.previous_status == "ACCEPTED"
        assert get_active_candidate_decision(db, app1, job_id).decision_status == "ON_HOLD"  # type: ignore[union-attr]
        assert db.get_email_draft(draft.id).approval_status == "SUPERSEDED"  # type: ignore[union-attr]

        history = get_decision_history(db, job_id=job_id, application_id=app1)
        assert len(history) == 2

        filtered = get_candidate_leaderboard(db, job_id, status_filter=["REJECTED"], min_score=50.0, search_query="bob")
        assert len(filtered) == 1
        assert filtered[0]["external_applicant_id"] == "APP-2"
    finally:
        db.close()
