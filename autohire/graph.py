"""Lightweight LangGraph StateGraph coordinating AutoHire AI Stages 3 -> 5."""

from __future__ import annotations

import argparse
import csv
import io
from typing import Any, Literal, TypedDict
from uuid import uuid4

import pandas as pd
from langgraph.graph import END, START, StateGraph

from autohire.agents.candidate_screener import screen_candidate_evidence
from autohire.db import AutoHireDatabase
from autohire.email_dispatcher import dispatch_approved_emails
from autohire.ingestion import applications_to_dataframe, ingest_csv, persist_applications
from autohire.rag import build_faiss_index, retrieve_candidate_evidence
from autohire.schemas import (
    CandidateEvidenceAssessment,
    CandidateScorecard,
    DeliveryMode,
    EmailDraftSchema,
    JDRubric,
    RAGMode,
    SkillEvidence,
)
from autohire.scoring import calculate_candidate_score
from autohire.services.audit_service import export_delivery_audit_csv, get_delivery_audit_logs
from autohire.services.communication_service import (
    approve_email_draft,
    generate_drafts_for_decided_candidates,
)
from autohire.services.decision_service import record_candidate_decision
from autohire.services.rubric_service import (
    approve_jd_rubric,
    create_and_extract_rubric,
    require_approved_rubric,
)


class AutoHireWorkflowState(TypedDict, total=False):
    """Shared typed LangGraph state coordinating screening, HITL decisions, and dry-run dispatch."""

    thread_id: str
    job_id: int
    rubric_id: int
    rag_mode: RAGMode
    top_k_candidates: int | None
    application_ids: list[int] | None

    # Retrieval & Screening outputs
    retrieval_bundle: dict[str, Any]
    candidate_assessments: list[dict[str, Any]]
    scorecards: list[dict[str, Any]]
    criterion_breakdowns: dict[str, dict[str, str]]
    screening_errors: dict[str, str]

    # HR Decision routing counts
    accepted_ids: list[int]
    rejected_ids: list[int]
    on_hold_ids: list[int]
    pending_ids: list[int]

    # Communication & Dispatch state
    generated_draft_ids: list[int]
    approved_draft_ids: list[int]
    auto_approve_for_demo: bool
    hr_confirmed: bool
    delivery_mode: DeliveryMode
    dispatch_summary: dict[str, Any]
    audit_log_count: int
    audit_csv_bytes: bytes

    current_stage: str
    errors: list[str]


def _route_after_decisions(state: AutoHireWorkflowState) -> Literal["generate_drafts", "skip_communication"]:
    """Route to Agent 3 only if at least one candidate is ACCEPTED or REJECTED (skip ON_HOLD)."""
    if state.get("accepted_ids") or state.get("rejected_ids"):
        return "generate_drafts"
    return "skip_communication"


def _route_after_drafts(state: AutoHireWorkflowState) -> Literal["dispatch_dry_run", "delivery_audit"]:
    """Route to Dry-Run dispatcher only when HR explicitly confirmed and approved drafts exist."""
    if state.get("hr_confirmed") and state.get("approved_draft_ids"):
        return "dispatch_dry_run"
    return "delivery_audit"


def build_autohire_graph(
    db: AutoHireDatabase,
    *,
    vectorstore: Any | None = None,
    applications_df: pd.DataFrame | None = None,
    screener_llm: Any | None = None,
    fusion_llm: Any | None = None,
    communicator_llm: Any | None = None,
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
) -> Any:
    """Compile the Stage 4-5 LangGraph StateGraph backed by SQLite persistence."""

    def retrieve_evidence_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        job_id = int(state["job_id"])
        rubric = require_approved_rubric(db, job_id, rubric_id=state.get("rubric_id"))
        rag_mode: RAGMode = state.get("rag_mode", "RAG Fusion")

        app_rows = db.list_applications(job_id=job_id)
        if state.get("application_ids"):
            allowed = set(state["application_ids"] or [])
            app_rows = [row for row in app_rows if int(row["id"]) in allowed]
        if not app_rows:
            raise ValueError(f"No applications found for job_id={job_id}.")

        resolved_df = applications_df if applications_df is not None else applications_to_dataframe(app_rows)
        resolved_vs = vectorstore
        if resolved_vs is None:
            resolved_vs, resolved_df = build_faiss_index(app_rows, db=db)

        retrieval_res = retrieve_candidate_evidence(
            resolved_vs,
            resolved_df,
            rubric,
            rag_mode=rag_mode,
            top_k_candidates=state.get("top_k_candidates"),
            api_key=api_key,
            model=model,
            llm=fusion_llm,
        )
        db.upsert_workflow_execution(
            state["thread_id"],
            current_stage="EVIDENCE_RETRIEVED",
            workflow_status="IN_PROGRESS",
            checkpoint_state={"total_pool_size": retrieval_res.total_pool_size},
            job_id=job_id,
        )
        return {
            "rubric_id": rubric.id,
            "retrieval_bundle": retrieval_res.model_dump(),
            "current_stage": "EVIDENCE_RETRIEVED",
        }

    def candidate_screening_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        job_id = int(state["job_id"])
        rubric = require_approved_rubric(db, job_id, rubric_id=state.get("rubric_id"))
        from autohire.schemas import RetrievalBatchResult

        retrieval = RetrievalBatchResult.model_validate(state["retrieval_bundle"])
        assessments: list[dict[str, Any]] = []
        screening_errors: dict[str, str] = dict(state.get("screening_errors") or {})

        for bundle in retrieval.candidates:
            try:
                assessment = screen_candidate_evidence(
                    rubric,
                    bundle,
                    api_key=api_key,
                    model=model,
                    llm=screener_llm,
                )
                assessments.append(assessment.model_dump())
            except Exception as exc:
                screening_errors[bundle.external_applicant_id] = str(exc)

        db.upsert_workflow_execution(
            state["thread_id"],
            current_stage="SCREENING_ASSESSED",
            workflow_status="IN_PROGRESS",
            checkpoint_state={"assessed_count": len(assessments), "failed_count": len(screening_errors)},
            job_id=job_id,
        )
        return {
            "candidate_assessments": assessments,
            "screening_errors": screening_errors,
            "current_stage": "SCREENING_ASSESSED",
        }

    def python_scoring_and_save_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        job_id = int(state["job_id"])
        rubric = require_approved_rubric(db, job_id, rubric_id=state.get("rubric_id"))
        rag_mode: RAGMode = state.get("rag_mode", "RAG Fusion")

        from autohire.schemas import RetrievalBatchResult

        retrieval = RetrievalBatchResult.model_validate(state["retrieval_bundle"])
        bundle_by_id = {b.external_applicant_id: b for b in retrieval.candidates}

        app_rows = db.list_applications(job_id=job_id)
        app_id_by_ext = {str(r["external_applicant_id"]): int(r["id"]) for r in app_rows}

        scorecards: list[dict[str, Any]] = []
        breakdowns: dict[str, dict[str, str]] = {}

        for raw_assessment in state.get("candidate_assessments") or []:
            assessment = CandidateEvidenceAssessment.model_validate(raw_assessment)
            bundle = bundle_by_id[assessment.applicant_id]
            app_id = bundle.application_id or app_id_by_ext[assessment.applicant_id]

            scoring_res = calculate_candidate_score(
                rubric,
                assessment,
                bundle.full_resume_text,
                application_id=app_id,
                job_id=job_id,
                rubric_id=rubric.id,
                rag_mode=rag_mode,
                llm_model=model,
                external_applicant_id=bundle.external_applicant_id,
                retrieval_rrf_score=bundle.rrf_score,
            )
            db.upsert_screening_result(scoring_res.scorecard)
            scorecards.append(scoring_res.scorecard.model_dump())
            breakdowns[bundle.external_applicant_id] = scoring_res.criterion_explanations

        scorecards.sort(key=lambda s: (-float(s["total_score"]), int(s["application_id"])))
        db.upsert_workflow_execution(
            state["thread_id"],
            current_stage="SCORECARDS_SAVED",
            workflow_status="AWAITING_HUMAN",
            checkpoint_state={"scorecard_count": len(scorecards)},
            job_id=job_id,
        )
        return {
            "scorecards": scorecards,
            "criterion_breakdowns": breakdowns,
            "current_stage": "SCORECARDS_SAVED",
        }

    def check_hr_decisions_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        job_id = int(state["job_id"])
        leaderboard = db.get_leaderboard(job_id=job_id, rubric_id=state.get("rubric_id"))
        accepted_ids: list[int] = []
        rejected_ids: list[int] = []
        on_hold_ids: list[int] = []
        pending_ids: list[int] = []

        for row in leaderboard:
            app_id = int(row["application_id"])
            status = str(row["hr_status"]).upper()
            if status == "ACCEPTED":
                accepted_ids.append(app_id)
            elif status == "REJECTED":
                rejected_ids.append(app_id)
            elif status == "ON_HOLD":
                on_hold_ids.append(app_id)
            else:
                pending_ids.append(app_id)

        return {
            "accepted_ids": accepted_ids,
            "rejected_ids": rejected_ids,
            "on_hold_ids": on_hold_ids,
            "pending_ids": pending_ids,
            "current_stage": "DECISIONS_CHECKED",
        }

    def skip_communication_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        return {
            "generated_draft_ids": [],
            "approved_draft_ids": [],
            "current_stage": "COMMUNICATION_SKIPPED",
        }

    def generate_drafts_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        job_id = int(state["job_id"])
        summary = generate_drafts_for_decided_candidates(
            db,
            job_id=job_id,
            rubric_id=state.get("rubric_id"),
            api_key=api_key,
            model=model,
            llm=communicator_llm,
        )
        draft_ids = [d.id for d in summary.drafts]

        # Also recognize already-approved drafts for this job if caller passed/approved externally
        approved_rows = db.list_email_drafts(job_id=job_id, approval_status="APPROVED")
        approved_ids = [int(r["id"]) for r in approved_rows]

        if state.get("auto_approve_for_demo"):
            for d_id in draft_ids:
                approved = approve_email_draft(db, draft_id=d_id, approved_by="hr_recruiter")
                if approved.id not in approved_ids:
                    approved_ids.append(approved.id)

        db.upsert_workflow_execution(
            state["thread_id"],
            current_stage="DRAFTS_GENERATED",
            workflow_status="AWAITING_HUMAN" if not state.get("hr_confirmed") else "IN_PROGRESS",
            checkpoint_state={"generated_draft_ids": draft_ids, "approved_draft_ids": approved_ids},
            job_id=job_id,
        )
        return {
            "generated_draft_ids": draft_ids,
            "approved_draft_ids": approved_ids,
            "current_stage": "DRAFTS_GENERATED",
        }

    def dispatch_dry_run_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        job_id = int(state["job_id"])
        delivery_mode: DeliveryMode = state.get("delivery_mode", "DRY_RUN")
        dispatch_res = dispatch_approved_emails(
            db,
            job_id=job_id,
            draft_ids=state.get("approved_draft_ids"),
            delivery_mode=delivery_mode,
            hr_confirmed=bool(state.get("hr_confirmed")),
        )
        return {
            "dispatch_summary": dispatch_res.model_dump(),
            "current_stage": "DISPATCHED_DRY_RUN",
        }

    def delivery_audit_node(state: AutoHireWorkflowState) -> dict[str, Any]:
        job_id = int(state["job_id"])
        logs = get_delivery_audit_logs(db, job_id=job_id)
        csv_bytes = export_delivery_audit_csv(db, job_id=job_id)
        db.upsert_workflow_execution(
            state["thread_id"],
            current_stage="COMPLETED",
            workflow_status="COMPLETED",
            checkpoint_state={"audit_log_count": len(logs)},
            job_id=job_id,
        )
        return {
            "audit_log_count": len(logs),
            "audit_csv_bytes": csv_bytes,
            "current_stage": "COMPLETED",
        }

    graph = StateGraph(AutoHireWorkflowState)
    graph.add_node("retrieve_evidence", retrieve_evidence_node)
    graph.add_node("candidate_screening", candidate_screening_node)
    graph.add_node("python_scoring", python_scoring_and_save_node)
    graph.add_node("check_decisions", check_hr_decisions_node)
    graph.add_node("skip_communication", skip_communication_node)
    graph.add_node("generate_drafts", generate_drafts_node)
    graph.add_node("dispatch_dry_run", dispatch_dry_run_node)
    graph.add_node("delivery_audit", delivery_audit_node)

    graph.add_edge(START, "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "candidate_screening")
    graph.add_edge("candidate_screening", "python_scoring")
    graph.add_edge("python_scoring", "check_decisions")
    graph.add_conditional_edges(
        "check_decisions",
        _route_after_decisions,
        {
            "generate_drafts": "generate_drafts",
            "skip_communication": "skip_communication",
        },
    )
    graph.add_edge("skip_communication", "delivery_audit")
    graph.add_conditional_edges(
        "generate_drafts",
        _route_after_drafts,
        {
            "dispatch_dry_run": "dispatch_dry_run",
            "delivery_audit": "delivery_audit",
        },
    )
    graph.add_edge("dispatch_dry_run", "delivery_audit")
    graph.add_edge("delivery_audit", END)

    return graph.compile()


def run_autohire_workflow(
    db: AutoHireDatabase,
    *,
    job_id: int,
    rubric_id: int | None = None,
    rag_mode: RAGMode = "RAG Fusion",
    top_k_candidates: int | None = None,
    vectorstore: Any | None = None,
    applications_df: pd.DataFrame | None = None,
    screener_llm: Any | None = None,
    fusion_llm: Any | None = None,
    communicator_llm: Any | None = None,
    hr_confirmed: bool = False,
    auto_approve_for_demo: bool = False,
    delivery_mode: DeliveryMode = "DRY_RUN",
    api_key: str | None = None,
    model: str = "gpt-4o-mini",
    thread_id: str | None = None,
) -> AutoHireWorkflowState:
    """Execute the compiled Stage 4-5 LangGraph workflow end-to-end."""
    compiled = build_autohire_graph(
        db,
        vectorstore=vectorstore,
        applications_df=applications_df,
        screener_llm=screener_llm,
        fusion_llm=fusion_llm,
        communicator_llm=communicator_llm,
        api_key=api_key,
        model=model,
    )
    initial_state: AutoHireWorkflowState = {
        "thread_id": thread_id or f"run-{uuid4().hex[:12]}",
        "job_id": job_id,
        "rag_mode": rag_mode,
        "top_k_candidates": top_k_candidates,
        "hr_confirmed": hr_confirmed,
        "auto_approve_for_demo": auto_approve_for_demo,
        "delivery_mode": delivery_mode,
    }
    if rubric_id is not None:
        initial_state["rubric_id"] = rubric_id
    return compiled.invoke(initial_state)


def _run_offline_demo() -> None:
    """Run an end-to-end Stages 2-5 dry-run pipeline demo with deterministic offline mocks."""
    import json as _json

    class _DemoRubricLLM:
        def invoke(self, _msgs):  # noqa: ANN001
            return JDRubric(
                job_title="Python Backend Developer",
                must_have_skills=["Python", "FastAPI", "SQL", "REST APIs"],
                nice_to_have_skills=["Docker", "PostgreSQL", "AWS"],
                min_years_experience=2.0,
                required_qualifications=["B.S. in Computer Science"],
                evaluation_criteria=["Production API engineering"],
            )

    class _DemoFusionLLM:
        def generate_subquestions(self, _q: str) -> list[str]:
            return [
                "1. Python and FastAPI REST API backend development",
                "2. SQL and PostgreSQL relational database experience",
                "3. Docker and AWS cloud deployment",
            ]

    def _demo_screener_llm(bundle):  # noqa: ANN001
        ext_id = bundle.external_applicant_id
        if ext_id == "APP-101":
            return CandidateEvidenceAssessment(
                applicant_id=ext_id,
                matched_skills=[
                    SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="4 years Python backend experience"),
                    SkillEvidence(skill="FastAPI", category="MUST_HAVE", verbatim_quote="Built FastAPI microservices"),
                    SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="PostgreSQL and SQL optimization"),
                    SkillEvidence(skill="REST APIs", category="MUST_HAVE", verbatim_quote="designed scalable REST APIs"),
                    SkillEvidence(skill="Docker", category="NICE_TO_HAVE", verbatim_quote="deployed with Docker and AWS"),
                    SkillEvidence(skill="PostgreSQL", category="NICE_TO_HAVE", verbatim_quote="PostgreSQL and SQL optimization"),
                    SkillEvidence(skill="AWS", category="NICE_TO_HAVE", verbatim_quote="deployed with Docker and AWS"),
                ],
                estimated_relevant_years=4.0,
                experience_rating="EXCEEDS",
                experience_assessment="4 years backend Python/FastAPI engineering.",
                project_rating="HIGH",
                project_evidence_quote="Built FastAPI microservices serving 2M daily requests",
                project_relevance="Directly aligned production API project.",
                education_rating="MEETS",
                education_assessment="B.S. in Computer Science verified.",
                evaluation_explanation="Strong evidence across all must-have and nice-to-have skills.",
                review_recommendation="STRONG_FIT",
            )
        if ext_id == "APP-102":
            return CandidateEvidenceAssessment(
                applicant_id=ext_id,
                matched_skills=[
                    SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="Python scripting and Flask APIs"),
                    SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="wrote SQL reporting queries"),
                ],
                estimated_relevant_years=1.5,
                experience_rating="MODERATE",
                experience_assessment="1.5 years Python scripting and Flask APIs.",
                project_rating="MODERATE",
                project_evidence_quote="Built internal Flask reporting service",
                project_relevance="Moderate API exposure; no FastAPI/Docker cited.",
                education_rating="MEETS",
                education_assessment="B.S. in Computer Science verified.",
                evaluation_explanation="Solid Python/SQL foundation; FastAPI and REST APIs unverified.",
                review_recommendation="MODERATE_FIT",
            )
        return CandidateEvidenceAssessment(
            applicant_id=ext_id,
            matched_skills=[
                SkillEvidence(skill="SQL", category="MUST_HAVE", verbatim_quote="basic SQL queries for reporting"),
            ],
            estimated_relevant_years=0.5,
            experience_rating="LOW",
            experience_assessment="Primarily frontend UI internship with limited SQL.",
            project_rating="LOW",
            project_evidence_quote="Created React portfolio dashboard",
            project_relevance="Frontend-focused project work.",
            education_rating="PARTIAL",
            education_assessment="Associate coursework noted.",
            evaluation_explanation="Python, FastAPI, and REST APIs unverified in resume.",
            review_recommendation="LOW_EVIDENCE_FIT",
        )

    def _demo_communicator_llm(ctx):  # noqa: ANN001
        name = ctx["candidate_name"]
        role = ctx["job_title"]
        if ctx["decision_status"] == "ACCEPTED":
            strengths = ", ".join(ctx["verified_strengths"][:4])
            return EmailDraftSchema(
                email_type="OFFER_NEXT_STEPS",
                subject=f"Next Steps for {role} — AutoHire AI Recruiting",
                body_text=(
                    f"Hi {name},\n\nCongratulations! Our hiring team reviewed your application for {role} "
                    f"and would love to move forward to the next interview round. We were especially impressed by "
                    f"your verified strengths in {strengths}.\n\nPlease reply with your availability this week.\n\n"
                    "Best regards,\nAutoHire AI Recruiting Team"
                ),
            )
        gaps = ", ".join(ctx["identified_skill_gaps"][:3]) or "production backend depth"
        return EmailDraftSchema(
            email_type="REJECTION_FEEDBACK",
            subject=f"Application Update: {role}",
            body_text=(
                f"Hi {name},\n\nThank you for applying for {role}. After careful review, we will not be moving "
                f"forward for this cohort. To support future applications, gaining hands-on experience in {gaps} "
                "would strengthen your profile for similar backend roles.\n\nWe appreciate your time and encourage you to "
                "apply again.\n\nBest regards,\nAutoHire AI Recruiting Team"
            ),
        )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["Applicant ID", "Name", "Email", "Role", "Resume"])
    writer.writeheader()
    writer.writerows(
        [
            {
                "Applicant ID": "APP-101",
                "Name": "Aarav Sharma",
                "Email": "aarav@example.com",
                "Role": "Python Backend Developer",
                "Resume": (
                    "B.S. in Computer Science. 4 years Python backend experience. Built FastAPI microservices "
                    "serving 2M daily requests, designed scalable REST APIs, PostgreSQL and SQL optimization, "
                    "and deployed with Docker and AWS."
                ),
            },
            {
                "Applicant ID": "APP-102",
                "Name": "Maya Lin",
                "Email": "maya@example.com",
                "Role": "Python Backend Developer",
                "Resume": (
                    "B.S. in Computer Science. 1.5 years Python scripting and Flask APIs. Built internal Flask "
                    "reporting service and wrote SQL reporting queries."
                ),
            },
            {
                "Applicant ID": "APP-103",
                "Name": "Jordan Lee",
                "Email": "jordan@example.com",
                "Role": "Python Backend Developer",
                "Resume": (
                    "Associate coursework in web development. Created React portfolio dashboard and wrote basic "
                    "SQL queries for reporting."
                ),
            },
        ]
    )

    db = AutoHireDatabase(":memory:")
    try:
        report = persist_applications(db, ingest_csv(buf.getvalue().encode("utf-8")))
        vectorstore, apps_df = build_faiss_index(report.records, db=db)

        draft_rubric = create_and_extract_rubric(
            db,
            "Seeking a Python Backend Developer with 2+ years FastAPI, SQL, and REST APIs.",
            llm=_DemoRubricLLM(),
        )
        approved_rubric = approve_jd_rubric(db, draft_rubric.id, approved_by="hr_lead")

        # Pass 1: Screen & score candidates (pauses at HITL leaderboard)
        pre_decision = run_autohire_workflow(
            db,
            job_id=approved_rubric.job_id,
            rubric_id=approved_rubric.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=_demo_screener_llm,
            fusion_llm=_DemoFusionLLM(),
        )

        # HR records explicit decisions: APP-101 ACCEPTED, APP-102 ON_HOLD, APP-103 REJECTED
        app_by_ext = {sc["external_applicant_id"]: int(sc["application_id"]) for sc in pre_decision["scorecards"]}
        record_candidate_decision(db, application_id=app_by_ext["APP-101"], job_id=approved_rubric.job_id, decision_status="ACCEPTED", decision_reason="Top backend fit")
        record_candidate_decision(db, application_id=app_by_ext["APP-102"], job_id=approved_rubric.job_id, decision_status="ON_HOLD", decision_reason="Hold for second role")
        record_candidate_decision(db, application_id=app_by_ext["APP-103"], job_id=approved_rubric.job_id, decision_status="REJECTED", decision_reason="Missing core FastAPI/Python depth")

        # Pass 2: Complete workflow with Agent 3 drafting, HR approval, and DRY_RUN dispatch
        final_state = run_autohire_workflow(
            db,
            job_id=approved_rubric.job_id,
            rubric_id=approved_rubric.id,
            vectorstore=vectorstore,
            applications_df=apps_df,
            screener_llm=_demo_screener_llm,
            fusion_llm=_DemoFusionLLM(),
            communicator_llm=_demo_communicator_llm,
            auto_approve_for_demo=True,
            hr_confirmed=True,
            delivery_mode="DRY_RUN",
        )

        print("=== TOP SCORECARD (APP-101) ===")
        print(_json.dumps(final_state["scorecards"][0], indent=2))
        print("\n=== GENERATED EMAIL DRAFTS (ON_HOLD EXCLUDED) ===")
        for d in db.list_email_drafts(approved_rubric.job_id):
            print(f"[{d['external_applicant_id']} | {d['email_type']} | {d['approval_status']}] Subject: {d['subject']}")
            print(d["body_text"])
            print("-" * 60)
        print("\n=== DRY_RUN AUDIT CSV ===")
        print(final_state["audit_csv_bytes"].decode("utf-8"))
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoHire AI Stage 4-5 LangGraph runner")
    parser.add_argument("--demo", action="store_true", help="Run offline end-to-end screening and dry-run demo")
    args = parser.parse_args()
    if args.demo:
        _run_offline_demo()
