"""Stage 4 tests: deterministic Python 50/25/15/10 scoring, Agent 2 screening, and batch fault isolation."""

from __future__ import annotations

from autohire.agents.candidate_screener import RAGCandidateScreener, screen_candidate_evidence
from autohire.db import AutoHireDatabase
from autohire.schemas import (
    ApplicantRecord,
    CandidateEvidenceAssessment,
    CandidateEvidenceBundle,
    JDRubric,
    RetrievalBatchResult,
    RetrievedChunk,
    SkillEvidence,
)
from autohire.scoring import calculate_candidate_score, verify_quote_in_resume
from autohire.services.rubric_service import approve_jd_rubric, create_and_extract_rubric
from autohire.services.screening_service import run_candidate_screening


def _rubric(*, with_nice: bool = True, with_qual: bool = True) -> JDRubric:
    return JDRubric(
        job_title="Python Backend Developer",
        must_have_skills=["Python", "FastAPI", "SQL", "REST APIs"],
        nice_to_have_skills=["Docker", "AWS"] if with_nice else [],
        min_years_experience=2.0,
        required_qualifications=["B.S. in Computer Science"] if with_qual else [],
        evaluation_criteria=["Production API engineering"],
    )


def test_deterministic_scoring_and_quote_verification() -> None:
    resume = (
        "B.S. in Computer Science. 4 years building Python backend services with FastAPI, SQL, "
        "and REST APIs. Built an event-driven billing microservice deployed on Docker."
    )
    rubric = _rubric()
    assessment = CandidateEvidenceAssessment(
        applicant_id="APP-1",
        matched_skills=[
            SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="Python backend services"),
            SkillEvidence(skill="FastAPI", category="MUST_HAVE", verbatim_quote="with FastAPI, SQL"),
            SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="FastAPI, SQL"),
            # Fabricated quote not present in resume -> must receive 0 points
            SkillEvidence(skill="REST APIs", category="MUST_HAVE", verbatim_quote="Architected GraphQL federation"),
            SkillEvidence(skill="Docker", category="NICE_TO_HAVE", verbatim_quote="deployed on Docker"),
        ],
        supporting_evidence=["Python backend services with FastAPI, SQL"],
        estimated_relevant_years=4.0,
        experience_rating="EXCEEDS",
        experience_assessment="4 years relevant Python backend engineering.",
        project_rating="HIGH",
        project_evidence_quote="Built an event-driven billing microservice deployed on Docker",
        project_relevance="Directly aligned billing microservice.",
        education_rating="MEETS",
        education_assessment="B.S. in Computer Science verified.",
        evaluation_explanation="Strong backend profile; REST APIs quote invalid.",
        review_recommendation="STRONG_FIT",
    )

    res1 = calculate_candidate_score(
        rubric,
        assessment,
        resume,
        application_id=1,
        job_id=1,
        rubric_id=1,
        rag_mode="RAG Fusion",
        llm_model="gpt-4o-mini",
    )
    res2 = calculate_candidate_score(
        rubric,
        assessment,
        resume,
        application_id=1,
        job_id=1,
        rubric_id=1,
        rag_mode="RAG Fusion",
        llm_model="gpt-4o-mini",
    )

    # Identical inputs -> identical deterministic outputs
    assert res1.scorecard.model_dump(exclude={"screened_at"}) == res2.scorecard.model_dump(exclude={"screened_at"})

    # 3/4 must-have (30.0) + 1/2 nice-to-have (5.0) = 35.0
    assert res1.scorecard.skill_score == 35.0
    # 4/2 capped at 1.0 * 15 + EXCEEDS(10) = 25.0
    assert res1.scorecard.experience_score == 25.0
    # HIGH with verified quote = 15.0
    assert res1.scorecard.project_score == 15.0
    # MEETS = 8.5
    assert res1.scorecard.education_score == 8.5
    assert res1.scorecard.total_score == 83.5

    assert "REST APIs (Unverified in Resume)" in res1.scorecard.missing_skills
    assert "AWS (Unverified in Resume)" in res1.scorecard.missing_skills
    assert len(res1.scorecard.matched_skills) == 4


def test_scoring_edge_cases_no_arbitrary_penalties_and_unquoted_project_zero() -> None:
    resume = "Built internal Python FastAPI SQL REST APIs platform for customer analytics."
    rubric = _rubric(with_nice=False, with_qual=False)
    assessment = CandidateEvidenceAssessment(
        applicant_id="APP-2",
        matched_skills=[
            SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="Python FastAPI SQL"),
            SkillEvidence(skill="FastAPI", category="MUST_HAVE", verbatim_quote="Python FastAPI SQL"),
            SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="Python FastAPI SQL"),
            SkillEvidence(skill="REST APIs", category="MUST_HAVE", verbatim_quote="REST APIs platform"),
        ],
        estimated_relevant_years=None,  # Duration omitted in resume
        experience_rating="MODERATE",
        experience_assessment="Relevant work cited without explicit years.",
        project_rating="HIGH",
        project_evidence_quote="Invented quote missing from text",
        project_relevance="Cited project.",
        education_rating="UNVERIFIED",
        education_assessment="No degree mentioned.",
        evaluation_explanation="All must-haves verified; project quote invalid.",
        review_recommendation="MODERATE_FIT",
    )

    res = calculate_candidate_score(
        rubric,
        assessment,
        resume,
        application_id=2,
        job_id=1,
        rubric_id=1,
        rag_mode="Generic RAG",
        llm_model="gpt-4o-mini",
    )
    assert res.scorecard.skill_score == 50.0  # Full 50 reallocated when nice_to_have is empty
    assert res.scorecard.experience_score == 16.5  # 6.0 tier + 0.7 * 15.0 fallback = 16.5
    assert res.scorecard.project_score == 0.0  # Unverified project quote gets 0.0
    assert res.scorecard.education_score == 10.0  # No required_qualifications -> not penalized
    assert res.scorecard.total_score == 76.5
    assert verify_quote_in_resume("Python FastAPI SQL", resume) is True
    assert verify_quote_in_resume("abc", resume) is False


def test_agent2_screener_and_batch_fault_isolation() -> None:
    db = AutoHireDatabase(":memory:")
    try:
        class _MockRubricLLM:
            def invoke(self, _msgs):  # noqa: ANN001
                return _rubric()

        draft_rubric = create_and_extract_rubric(
            db,
            "Looking for a Python Backend Developer with FastAPI, SQL, and REST APIs.",
            llm=_MockRubricLLM(),
        )
        approved = approve_jd_rubric(db, draft_rubric.id)

        rec_ok = ApplicantRecord(
            external_applicant_id="APP-OK",
            full_name="Good Candidate",
            email="good@example.com",
            resume_text="3 years Python, FastAPI, SQL, REST APIs, and Docker backend experience.",
        )
        rec_fail = ApplicantRecord(
            external_applicant_id="APP-FAIL",
            full_name="Failing LLM Candidate",
            email="fail@example.com",
            resume_text="Python developer with SQL and REST APIs.",
        )
        _, app_ok_id, _ = db.upsert_candidate_and_application(rec_ok, job_id=approved.job_id)
        _, app_fail_id, _ = db.upsert_candidate_and_application(rec_fail, job_id=approved.job_id)

        retrieval = RetrievalBatchResult(
            rag_mode="RAG Fusion",
            queries_used=["Python FastAPI SQL"],
            total_pool_size=2,
            candidates=[
                CandidateEvidenceBundle(
                    external_applicant_id="APP-OK",
                    application_id=app_ok_id,
                    full_name="Good Candidate",
                    email="good@example.com",
                    full_resume_text=rec_ok.resume_text,
                    rrf_score=0.05,
                    rank=1,
                    matched_chunks=[
                        RetrievedChunk(chunk_text=rec_ok.resume_text, distance_score=0.2, similarity_score=0.9)
                    ],
                ),
                CandidateEvidenceBundle(
                    external_applicant_id="APP-FAIL",
                    application_id=app_fail_id,
                    full_name="Failing LLM Candidate",
                    email="fail@example.com",
                    full_resume_text=rec_fail.resume_text,
                    rrf_score=0.03,
                    rank=2,
                    matched_chunks=[],
                ),
            ],
        )

        class _PartialFailingScreenerLLM:
            def with_structured_output(self, _schema):  # noqa: ANN001
                return self

            def invoke(self, messages):  # noqa: ANN001
                text = messages[-1].content
                if "APP-FAIL" in text:
                    raise TimeoutError("Simulated OpenAI timeout for APP-FAIL")
                return CandidateEvidenceAssessment(
                    applicant_id="APP-OK",
                    matched_skills=[
                        SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="3 years Python, FastAPI"),
                        SkillEvidence(skill="FastAPI", category="MUST_HAVE", verbatim_quote="FastAPI, SQL, REST APIs"),
                        SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="FastAPI, SQL, REST APIs"),
                        SkillEvidence(skill="REST APIs", category="MUST_HAVE", verbatim_quote="SQL, REST APIs"),
                    ],
                    estimated_relevant_years=3.0,
                    experience_rating="HIGH",
                    experience_assessment="3 years Python backend.",
                    project_rating="MODERATE",
                    project_evidence_quote="Docker backend experience",
                    project_relevance="Containerized backend work.",
                    education_rating="UNVERIFIED",
                    education_assessment="Not listed.",
                    evaluation_explanation="Strong backend fit.",
                    review_recommendation="STRONG_FIT",
                )

        # Direct RAGCandidateScreener check
        single = RAGCandidateScreener(llm=_PartialFailingScreenerLLM()).screen(
            approved,
            retrieval.candidates[0],
        )
        assert single.applicant_id == "APP-OK"

        # Batch screening isolates APP-FAIL while persisting APP-OK
        progress_events: list[tuple[int, int, str]] = []
        summary = run_candidate_screening(
            db,
            job_id=approved.job_id,
            rubric_id=approved.id,
            rag_mode="RAG Fusion",
            retrieval_result=retrieval,
            screener_llm=_PartialFailingScreenerLLM(),
            progress_callback=lambda i, n, ext: progress_events.append((i, n, ext)),
        )
        assert summary.total_candidates == 2
        assert summary.screened_count == 1
        assert summary.failed_count == 1
        assert "APP-FAIL" in summary.errors
        assert summary.scorecards[0].external_applicant_id == "APP-OK"
        assert len(progress_events) == 2

        board = db.get_leaderboard(approved.job_id)
        assert len(board) == 1
        assert board[0]["hr_status"] == "PENDING_REVIEW"  # Never auto-rejected or auto-accepted
    finally:
        db.close()
