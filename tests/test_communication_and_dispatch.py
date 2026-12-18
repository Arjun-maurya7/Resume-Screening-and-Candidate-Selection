"""Stage 5 tests: Agent 3 drafts, ON_HOLD suppression, approval enforcement, duplicate guard, dry-run & audit CSV."""

from __future__ import annotations

import csv
import io

import pytest

from autohire.agents.communicator import CommunicationEligibilityError, generate_candidate_email
from autohire.db import AutoHireDatabase
from autohire.email_dispatcher import DispatchPermissionError, dispatch_approved_emails
from autohire.schemas import ApplicantRecord, CandidateScorecard, EmailDraftSchema, JDRubric, SkillEvidence
from autohire.services.audit_service import export_delivery_audit_csv, get_delivery_audit_logs
from autohire.services.communication_service import (
    approve_email_draft,
    discard_email_draft,
    edit_email_draft,
    generate_drafts_for_decided_candidates,
)
from autohire.services.decision_service import record_candidate_decision


def _mock_communicator(ctx):  # noqa: ANN001
    if ctx["decision_status"] == "ACCEPTED":
        return EmailDraftSchema(
            email_type="OFFER_NEXT_STEPS",
            subject=f"Next Steps for {ctx['job_title']}",
            body_text=f"Congrats {ctx['candidate_name']}! Verified strengths: {', '.join(ctx['verified_strengths'])}.",
        )
    return EmailDraftSchema(
        email_type="REJECTION_FEEDBACK",
        subject=f"Update on {ctx['job_title']}",
        body_text=f"Thank you {ctx['candidate_name']}. Growth areas: {', '.join(ctx['identified_skill_gaps'])}.",
    )


def test_communicator_on_hold_suppression_approval_and_dry_run_audit() -> None:
    db = AutoHireDatabase(":memory:")
    try:
        job_id = db.create_job_description("Python Developer", "Python and FastAPI APIs.")
        rubric = db.save_jd_rubric(
            job_id,
            JDRubric(job_title="Python Developer", must_have_skills=["Python", "FastAPI"]),
            approval_status="APPROVED",
        )

        # ON_HOLD and PENDING_REVIEW direct call must raise CommunicationEligibilityError
        with pytest.raises(CommunicationEligibilityError):
            generate_candidate_email(rubric, {"external_applicant_id": "X"}, "ON_HOLD", llm=_mock_communicator)
        with pytest.raises(CommunicationEligibilityError):
            generate_candidate_email(rubric, {"external_applicant_id": "X"}, "PENDING_REVIEW", llm=_mock_communicator)

        # Seed 4 candidates: ACCEPTED, REJECTED, ON_HOLD, and ACCEPTED without email
        apps: dict[str, int] = {}
        for ext_id, name, email in [
            ("ACC-1", "Alice", "alice@example.com"),
            ("REJ-1", "Bob", "bob@example.com"),
            ("HOLD-1", "Cara", "cara@example.com"),
            ("NOEMAIL-1", "Dan", None),
        ]:
            _, app_id, _ = db.upsert_candidate_and_application(
                ApplicantRecord(
                    external_applicant_id=ext_id,
                    full_name=name,
                    email=email,
                    resume_text="Python FastAPI resume",
                ),
                job_id=job_id,
            )
            apps[ext_id] = app_id
            db.upsert_screening_result(
                CandidateScorecard(
                    application_id=app_id,
                    external_applicant_id=ext_id,
                    job_id=job_id,
                    rubric_id=rubric.id,
                    rag_mode="Generic RAG",
                    total_score=80.0 if ext_id == "ACC-1" else 40.0,
                    skill_score=40.0 if ext_id == "ACC-1" else 20.0,
                    experience_score=20.0,
                    project_score=10.0,
                    education_score=10.0 if ext_id == "ACC-1" else 0.0,
                    matched_skills=[SkillEvidence(skill="Python", category="MUST_HAVE", verbatim_quote="Python")],
                    missing_skills=["FastAPI (Unverified in Resume)"] if ext_id == "REJ-1" else [],
                    supporting_evidence=[],
                    experience_assessment="Relevant",
                    project_relevance="Relevant",
                    education_assessment="Meets",
                    evaluation_explanation="Summary",
                    review_recommendation="STRONG_FIT" if ext_id == "ACC-1" else "LOW_EVIDENCE_FIT",
                    llm_model="gpt-4o-mini",
                )
            )

        record_candidate_decision(db, application_id=apps["ACC-1"], job_id=job_id, decision_status="ACCEPTED")
        record_candidate_decision(db, application_id=apps["REJ-1"], job_id=job_id, decision_status="REJECTED")
        record_candidate_decision(db, application_id=apps["HOLD-1"], job_id=job_id, decision_status="ON_HOLD")
        record_candidate_decision(db, application_id=apps["NOEMAIL-1"], job_id=job_id, decision_status="ACCEPTED")

        gen_summary = generate_drafts_for_decided_candidates(db, job_id=job_id, llm=_mock_communicator)
        assert gen_summary.generated_count == 2
        assert gen_summary.skipped_on_hold == 1
        assert len(gen_summary.missing_email_warnings) == 1

        drafts = {d.application_id: d for d in gen_summary.drafts}
        assert apps["HOLD-1"] not in drafts
        offer_draft = drafts[apps["ACC-1"]]
        rej_draft = drafts[apps["REJ-1"]]
        assert offer_draft.email_type == "OFFER_NEXT_STEPS"
        assert rej_draft.email_type == "REJECTION_FEEDBACK"
        assert "Python" in offer_draft.body_text
        assert "FastAPI" in rej_draft.body_text

        # Without hr_confirmed=True, dispatcher rejects
        with pytest.raises(DispatchPermissionError):
            dispatch_approved_emails(db, job_id=job_id, hr_confirmed=False)

        # Unapproved DRAFT and DISCARDED drafts cannot be dispatched
        edited = edit_email_draft(
            db,
            draft_id=offer_draft.id,
            subject="Updated Next Steps",
            body_text=offer_draft.body_text + "\nLooking forward to chatting.",
        )
        assert edited.is_edited is True
        assert edited.approval_status == "DRAFT"

        discarded = discard_email_draft(db, draft_id=rej_draft.id)
        assert discarded.approval_status == "DISCARDED"

        blocked_try = dispatch_approved_emails(
            db,
            job_id=job_id,
            draft_ids=[edited.id, discarded.id],
            hr_confirmed=True,
        )
        assert blocked_try.sent_count == 0
        assert set(blocked_try.blocked_unapproved_ids) == {edited.id, discarded.id}

        # Approve offer draft and execute DRY_RUN dispatch
        approved_offer = approve_email_draft(db, draft_id=edited.id, approved_by="hr_lead")
        assert approved_offer.approval_status == "APPROVED"

        first_dispatch = dispatch_approved_emails(db, job_id=job_id, hr_confirmed=True, dispatched_by="hr_lead")
        assert first_dispatch.sent_count == 1
        assert first_dispatch.results[0].dispatch_status == "SIMULATED_SENT"

        # Second dispatch of the same draft is blocked as BLOCKED_DUPLICATE
        second_dispatch = dispatch_approved_emails(
            db,
            job_id=job_id,
            draft_ids=[approved_offer.id],
            hr_confirmed=True,
        )
        assert second_dispatch.sent_count == 0
        assert second_dispatch.blocked_duplicate_count == 1
        assert second_dispatch.results[0].dispatch_status == "BLOCKED_DUPLICATE"

        # Audit log & CSV export
        logs = get_delivery_audit_logs(db, job_id=job_id)
        assert len(logs) == 2
        csv_bytes = export_delivery_audit_csv(db, job_id=job_id)
        rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
        assert len(rows) == 2
        assert {r["dispatch_status"] for r in rows} == {"SIMULATED_SENT", "BLOCKED_DUPLICATE"}
    finally:
        db.close()


def test_real_smtp_mode_with_mocked_smtplib_duplicate_block_and_error_isolation() -> None:
    """Verify Gmail TLS SMTP flow, duplicate SENT prevention, reserved-domain safety, and error scrubbing."""
    import smtplib

    from autohire.config import load_config

    sent_payloads: list[tuple[str, str, str, str, int, bool]] = []

    class _FakeSMTP:
        def __init__(self, host: str, port: int = 587, timeout: int = 15) -> None:
            self.host = host
            self.port = port
            self.tls_started = False
            self.logged_in: tuple[str, str] | None = None
            self.closed = False

        def starttls(self) -> None:
            self.tls_started = True

        def login(self, *, user: str, password: str) -> None:
            self.logged_in = (user, password)

        def sendmail(self, from_addr: str, to_addr: str, msg_str: str) -> None:
            if "fail-auth" in to_addr:
                raise smtplib.SMTPAuthenticationError(535, b"Auth failed with secret fake-app-pwd-123")
            sent_payloads.append((from_addr, to_addr, msg_str, self.host, self.port, self.tls_started))

        def close(self) -> None:
            self.closed = True

    smtp_cfg = load_config(
        {
            "EMAIL_MODE": "SMTP",
            "SMTP_HOST": "smtp.gmail.com",
            "SMTP_PORT": "587",
            "SMTP_USE_TLS": "true",
            "SMTP_EMAIL": "sender.test@gmail.com",
            "SMTP_PASSWORD": "fake-app-pwd-123",
            "SQLITE_DB_PATH": ":memory:",
        }
    )

    db = AutoHireDatabase(":memory:")
    try:
        job_id = db.create_job_description("Backend Dev", "Python FastAPI")
        db.save_jd_rubric(job_id, JDRubric(job_title="Backend Dev", must_have_skills=["Python"]), approval_status="APPROVED")

        draft_ids: list[int] = []
        for ext_id, recipient in [
            ("REAL-1", "candidate.real@gmail.com"),
            ("SYN-BLOCK", "synthetic.demo@example.com"),
            ("ERR-1", "fail-auth@gmail.com"),
        ]:
            _, app_id, _ = db.upsert_candidate_and_application(
                ApplicantRecord(
                    external_applicant_id=ext_id,
                    full_name=ext_id,
                    email=recipient,
                    resume_text="Python FastAPI resume text",
                ),
                job_id=job_id,
            )
            dec = record_candidate_decision(db, application_id=app_id, job_id=job_id, decision_status="ACCEPTED")
            draft = db.create_email_draft(
                application_id=app_id,
                job_id=job_id,
                decision_id=dec.id,
                recipient_email=recipient,
                draft=EmailDraftSchema(
                    email_type="OFFER_NEXT_STEPS",
                    subject="Next Steps — Backend Dev",
                    body_text="Hi there,\n\nWe would love to schedule an interview.",
                ),
            )
            approved = approve_email_draft(db, draft_id=draft.id, approved_by="hr")
            draft_ids.append(approved.id)

        summary = dispatch_approved_emails(
            db,
            job_id=job_id,
            draft_ids=draft_ids,
            delivery_mode="SMTP",
            hr_confirmed=True,
            config=smtp_cfg,
            smtp_factory=_FakeSMTP,
        )
        assert summary.sent_count == 1
        assert summary.failed_count == 2  # 1 reserved @example.com block + 1 auth error isolated
        assert len(sent_payloads) == 1
        from_addr, to_addr, raw_msg, host, port, tls = sent_payloads[0]
        assert from_addr == "sender.test@gmail.com"
        assert to_addr == "candidate.real@gmail.com"
        assert host == "smtp.gmail.com" and port == 587 and tls is True
        assert "Subject:" in raw_msg and "From: sender.test@gmail.com" in raw_msg

        # Verify password was scrubbed from logged auth error message
        logs = db.list_dispatch_logs(job_id=job_id, delivery_mode="SMTP")
        err_logs = [r for r in logs if r["recipient_email"] == "fail-auth@gmail.com"]
        assert len(err_logs) == 1
        assert "fake-app-pwd-123" not in (err_logs[0]["error_message"] or "")
        assert "***" in (err_logs[0]["error_message"] or "")

        # Second attempt for REAL-1 must be blocked as BLOCKED_DUPLICATE
        dup_summary = dispatch_approved_emails(
            db,
            job_id=job_id,
            draft_ids=[draft_ids[0]],
            delivery_mode="SMTP",
            hr_confirmed=True,
            config=smtp_cfg,
            smtp_factory=_FakeSMTP,
        )
        assert dup_summary.sent_count == 0
        assert dup_summary.blocked_duplicate_count == 1
        assert dup_summary.results[0].dispatch_status == "BLOCKED_DUPLICATE"
    finally:
        db.close()
