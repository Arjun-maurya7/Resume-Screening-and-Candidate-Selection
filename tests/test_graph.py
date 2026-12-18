"""Stage 5 tests: LangGraph conditional routing and end-to-end backend workflow."""

from __future__ import annotations

import csv
import io

from autohire.db import AutoHireDatabase
from autohire.graph import run_autohire_workflow
from autohire.ingestion import ingest_csv, persist_applications
from autohire.rag import build_faiss_index
from autohire.schemas import (
    CandidateEvidenceAssessment,
    EmailDraftSchema,
    JDRubric,
    SkillEvidence,
)
from autohire.services.decision_service import record_candidate_decision
from autohire.services.rubric_service import approve_jd_rubric, create_and_extract_rubric


def _build_3_candidate_csv() -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["Applicant ID", "Name", "Email", "Role", "Resume"])
    writer.writeheader()
    writer.writerows(
        [
            {
                "Applicant ID": "LG-1",
                "Name": "Alice",
                "Email": "alice@example.com",
                "Role": "Python Backend Developer",
                "Resume": "4 years Python, FastAPI, SQL, Docker REST APIs developer.",
            },
            {
                "Applicant ID": "LG-2",
                "Name": "Bob",
                "Email": "bob@example.com",
                "Role": "Python Backend Developer",
                "Resume": "2 years Python and SQL developer.",
            },
            {
                "Applicant ID": "LG-3",
                "Name": "Cara",
                "Email": "cara@example.com",
                "Role": "Python Backend Developer",
                "Resume": "Frontend React designer with basic SQL.",
            },
        ]
    )
    return buf.getvalue().encode("utf-8")


def test_langgraph_conditional_routing_and_full_dry_run_workflow() -> None:
    db = AutoHireDatabase(":memory:")
    try:
        class _RubricMock:
            def invoke(self, _msgs):  # noqa: ANN001
                return JDRubric(
                    job_title="Python Backend Developer",
                    must_have_skills=["Python", "FastAPI", "SQL"],
                    nice_to_have_skills=["Docker"],
                    min_years_experience=2.0,
                )

        class _FusionMock:
            def generate_subquestions(self, _q: str) -> list[str]:
                return ["1. Python FastAPI backend", "2. SQL and Docker"]

        def _screener_mock(bundle):  # noqa: ANN001
            ext = bundle.external_applicant_id
            if ext == "LG-1":
                return CandidateEvidenceAssessment(
                    applicant_id=ext,
                    matched_skills=[
                        SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="4 years Python, FastAPI"),
                        SkillEvidence(skill="FastAPI", category="MUST_HAVE", verbatim_quote="FastAPI, SQL"),
                        SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="FastAPI, SQL, Docker"),
                    ],
                    estimated_relevant_years=4.0,
                    experience_rating="EXCEEDS",
                    experience_assessment="4 years Python backend.",
                    project_rating="MODERATE",
                    project_evidence_quote="Docker REST APIs developer",
                    project_relevance="API work.",
                    education_rating="UNVERIFIED",
                    education_assessment="Not stated.",
                    evaluation_explanation="Strong fit.",
                    review_recommendation="STRONG_FIT",
                )
            return CandidateEvidenceAssessment(
                applicant_id=ext,
                matched_skills=[SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="SQL")],
                estimated_relevant_years=1.0,
                experience_rating="LOW",
                experience_assessment="Limited backend years.",
                project_rating="NONE",
                project_relevance="None cited.",
                education_rating="UNVERIFIED",
                education_assessment="Not stated.",
                evaluation_explanation="Gaps in Python/FastAPI.",
                review_recommendation="LOW_EVIDENCE_FIT",
            )

        def _comm_mock(ctx):  # noqa: ANN001
            if ctx["decision_status"] == "ACCEPTED":
                return EmailDraftSchema(
                    email_type="OFFER_NEXT_STEPS",
                    subject="Next Steps",
                    body_text=f"Hi {ctx['candidate_name']}, strengths: {', '.join(ctx['verified_strengths'])}.",
                )
            return EmailDraftSchema(
                email_type="REJECTION_FEEDBACK",
                subject="Application Update",
                body_text=f"Hi {ctx['candidate_name']}, feedback: {', '.join(ctx['identified_skill_gaps'])}.",
            )

        report = persist_applications(db, ingest_csv(_build_3_candidate_csv()))
        vectorstore, apps_df = build_faiss_index(report.records, db=db)

        draft_rubric = create_and_extract_rubric(
            db,
            "Seeking a Python Backend Developer with FastAPI, SQL, and Docker experience.",
            llm=_RubricMock(),
        )
        approved = approve_jd_rubric(db, draft_rubric.id)

        # Run 1: No HR decisions yet -> conditional routing must skip communication
        state_no_decisions = run_autohire_workflow(
            db,
            job_id=approved.job_id,
            rubric_id=approved.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=_screener_mock,
            fusion_llm=_FusionMock(),
            communicator_llm=_comm_mock,
            thread_id="thread-skip-test",
        )
        assert len(state_no_decisions["scorecards"]) == 3
        assert state_no_decisions["generated_draft_ids"] == []
        assert state_no_decisions["audit_log_count"] == 0
        assert db.get_workflow_execution("thread-skip-test")["workflow_status"] == "COMPLETED"  # type: ignore[index]

        # Run 2: Record ACCEPTED, ON_HOLD, REJECTED -> only ACCEPTED & REJECTED drafted & dry-run dispatched
        app_by_ext = {sc["external_applicant_id"]: int(sc["application_id"]) for sc in state_no_decisions["scorecards"]}
        record_candidate_decision(db, application_id=app_by_ext["LG-1"], job_id=approved.job_id, decision_status="ACCEPTED")
        record_candidate_decision(db, application_id=app_by_ext["LG-2"], job_id=approved.job_id, decision_status="ON_HOLD")
        record_candidate_decision(db, application_id=app_by_ext["LG-3"], job_id=approved.job_id, decision_status="REJECTED")

        state_full = run_autohire_workflow(
            db,
            job_id=approved.job_id,
            rubric_id=approved.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=_screener_mock,
            fusion_llm=_FusionMock(),
            communicator_llm=_comm_mock,
            auto_approve_for_demo=True,
            hr_confirmed=True,
            delivery_mode="DRY_RUN",
            thread_id="thread-full-test",
        )
        assert len(state_full["accepted_ids"]) == 1
        assert len(state_full["on_hold_ids"]) == 1
        assert len(state_full["rejected_ids"]) == 1
        assert len(state_full["generated_draft_ids"]) == 2
        assert state_full["dispatch_summary"]["sent_count"] == 2
        assert state_full["audit_log_count"] == 2

        csv_rows = list(csv.DictReader(io.StringIO(state_full["audit_csv_bytes"].decode("utf-8"))))
        assert {row["external_applicant_id"] for row in csv_rows} == {"LG-1", "LG-3"}
        assert "LG-2" not in {row["external_applicant_id"] for row in csv_rows}
    finally:
        db.close()
