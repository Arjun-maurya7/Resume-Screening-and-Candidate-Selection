"""Email Dispatcher supporting safe DRY_RUN default and optional Gmail TLS SMTP delivery."""

from __future__ import annotations

import smtplib
from collections.abc import Callable
from email.mime.text import MIMEText
from typing import Any

from pydantic import BaseModel, Field

from autohire.config import AppConfig, load_config
from autohire.db import AutoHireDatabase
from autohire.schemas import (
    DeliveryMode,
    DispatchResult,
    is_valid_email,
    utc_now_iso,
)

_RESERVED_EXAMPLE_DOMAINS = {"example.com", "example.org", "example.net"}


class DispatchPermissionError(PermissionError):
    """Raised when bulk email dispatch is invoked without explicit HR confirmation."""


class DispatchBatchSummary(BaseModel):
    """Structured summary of a bulk dispatch run."""

    job_id: int
    delivery_mode: DeliveryMode
    total_requested: int = Field(ge=0)
    sent_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    blocked_duplicate_count: int = Field(default=0, ge=0)
    blocked_unapproved_ids: list[int] = Field(default_factory=list)
    blocked_on_hold_ids: list[int] = Field(default_factory=list)
    results: list[DispatchResult] = Field(default_factory=list)


def _is_reserved_example_email(email: str) -> bool:
    if "@" not in email:
        return False
    domain = email.rsplit("@", 1)[-1].strip().lower()
    return domain in _RESERVED_EXAMPLE_DOMAINS or domain.endswith(".example") or domain.endswith(".invalid")


def _sanitize_error(exc: Exception, secret: str) -> str:
    msg = str(exc)
    if secret:
        msg = msg.replace(secret, "***")
    return msg


def _send_via_gmail_smtp(
    *,
    smtp_host: str,
    smtp_port: int,
    use_tls: bool,
    sender_email: str,
    sender_password: str,
    recipient_email: str,
    subject: str,
    body_text: str,
    smtp_factory: Callable[..., Any] | None = None,
) -> None:
    """Transmit a plain-text UTF-8 email using smtplib TLS login."""
    msg = MIMEText(body_text, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = recipient_email

    factory = smtp_factory or smtplib.SMTP
    connection = factory(smtp_host, port=smtp_port, timeout=15)
    try:
        if use_tls:
            connection.starttls()
        connection.login(user=sender_email, password=sender_password)
        connection.sendmail(sender_email, recipient_email, msg.as_string())
    finally:
        try:
            connection.close()
        except Exception:
            pass


def dispatch_approved_emails(
    db: AutoHireDatabase,
    *,
    job_id: int,
    draft_ids: list[int] | None = None,
    delivery_mode: DeliveryMode = "DRY_RUN",
    hr_confirmed: bool = False,
    dispatched_by: str = "hr_recruiter",
    config: AppConfig | None = None,
    smtp_factory: Callable[..., Any] | None = None,
    block_reserved_example_domains: bool = True,
) -> DispatchBatchSummary:
    """Dispatch HR-approved email drafts in DRY_RUN (default) or Gmail TLS SMTP mode."""
    if not hr_confirmed:
        raise DispatchPermissionError(
            "Explicit HR confirmation (`hr_confirmed=True`) is required before dispatching any emails."
        )

    if delivery_mode not in ("DRY_RUN", "SMTP"):
        raise ValueError(f"Unsupported delivery_mode '{delivery_mode}'. Expected 'DRY_RUN' or 'SMTP'.")

    resolved_config: AppConfig | None = None
    if delivery_mode == "SMTP":
        resolved_config = config or load_config()
        if not resolved_config.smtp_configured:
            raise ValueError(
                "Gmail SMTP credentials (SMTP_HOST, SMTP_EMAIL, SMTP_PASSWORD) are not configured in .env."
            )

    if draft_ids is None:
        candidate_draft_rows = db.list_email_drafts(job_id=job_id, approval_status="APPROVED")
        target_draft_ids = [int(row["id"]) for row in candidate_draft_rows]
    else:
        target_draft_ids = [int(did) for did in draft_ids]

    existing_logs = db.list_dispatch_logs(job_id=job_id)
    already_sent_dry_run_keys: set[tuple[int, int, str]] = {
        (int(row["application_id"]), int(row["job_id"]), str(row["email_type"]))
        for row in existing_logs
        if row["dispatch_status"] in ("SIMULATED_SENT", "SENT")
    }
    already_sent_smtp_keys: set[tuple[int, int, str]] = {
        (int(row["application_id"]), int(row["job_id"]), str(row["email_type"]))
        for row in existing_logs
        if row["delivery_mode"] == "SMTP" and row["dispatch_status"] == "SENT"
    }

    sent_count = 0
    failed_count = 0
    blocked_duplicate_count = 0
    blocked_unapproved_ids: list[int] = []
    blocked_on_hold_ids: list[int] = []
    results: list[DispatchResult] = []
    clean_actor = dispatched_by.strip() or "hr_recruiter"

    for draft_id in target_draft_ids:
        draft = db.get_email_draft(draft_id)
        if draft is None or draft.job_id != job_id:
            blocked_unapproved_ids.append(draft_id)
            continue

        if draft.approval_status != "APPROVED":
            blocked_unapproved_ids.append(draft_id)
            continue

        active_decision = db.get_active_decision(draft.application_id, job_id)
        expected_decision = "ACCEPTED" if draft.email_type == "OFFER_NEXT_STEPS" else "REJECTED"
        if active_decision is None or active_decision.decision_status != expected_decision:
            blocked_on_hold_ids.append(draft_id)
            continue

        dedup_key = (draft.application_id, job_id, draft.email_type)
        now = utc_now_iso()

        if delivery_mode == "DRY_RUN":
            if dedup_key in already_sent_dry_run_keys:
                res = DispatchResult(
                    draft_id=draft.id,
                    application_id=draft.application_id,
                    job_id=job_id,
                    recipient_email=draft.recipient_email,
                    email_type=draft.email_type,
                    delivery_mode="DRY_RUN",
                    dispatch_status="BLOCKED_DUPLICATE",
                    smtp_response="[DRY_RUN] Blocked duplicate dispatch",
                    error_message="Email already dispatched for this candidate, job, and decision type.",
                    dispatched_by=clean_actor,
                    dispatched_at=now,
                )
                db.log_email_dispatch(res)
                results.append(res)
                blocked_duplicate_count += 1
                continue

            if not is_valid_email(draft.recipient_email):
                res = DispatchResult(
                    draft_id=draft.id,
                    application_id=draft.application_id,
                    job_id=job_id,
                    recipient_email=draft.recipient_email,
                    email_type=draft.email_type,
                    delivery_mode="DRY_RUN",
                    dispatch_status="SIMULATED_FAILED",
                    smtp_response=None,
                    error_message=f"Invalid or missing recipient email: '{draft.recipient_email}'",
                    dispatched_by=clean_actor,
                    dispatched_at=now,
                )
                db.log_email_dispatch(res)
                results.append(res)
                failed_count += 1
                continue

            res = DispatchResult(
                draft_id=draft.id,
                application_id=draft.application_id,
                job_id=job_id,
                recipient_email=draft.recipient_email,
                email_type=draft.email_type,
                delivery_mode="DRY_RUN",
                dispatch_status="SIMULATED_SENT",
                smtp_response="[DRY_RUN] Simulated dispatch — no external email sent.",
                error_message=None,
                dispatched_by=clean_actor,
                dispatched_at=now,
            )
            db.log_email_dispatch(res)
            already_sent_dry_run_keys.add(dedup_key)
            results.append(res)
            sent_count += 1
            continue

        # Live Gmail SMTP mode
        assert resolved_config is not None
        if dedup_key in already_sent_smtp_keys or db.has_sent_smtp_email(draft.application_id, job_id, draft.email_type):
            res = DispatchResult(
                draft_id=draft.id,
                application_id=draft.application_id,
                job_id=job_id,
                recipient_email=draft.recipient_email,
                email_type=draft.email_type,
                delivery_mode="SMTP",
                dispatch_status="BLOCKED_DUPLICATE",
                smtp_response="[SMTP] Blocked duplicate live send",
                error_message="Real SMTP email already sent for this candidate, job, and decision type.",
                dispatched_by=clean_actor,
                dispatched_at=now,
            )
            db.log_email_dispatch(res)
            results.append(res)
            blocked_duplicate_count += 1
            continue

        if not is_valid_email(draft.recipient_email):
            res = DispatchResult(
                draft_id=draft.id,
                application_id=draft.application_id,
                job_id=job_id,
                recipient_email=draft.recipient_email,
                email_type=draft.email_type,
                delivery_mode="SMTP",
                dispatch_status="FAILED",
                smtp_response=None,
                error_message=f"Invalid or missing recipient email: '{draft.recipient_email}'",
                dispatched_by=clean_actor,
                dispatched_at=now,
            )
            db.log_email_dispatch(res)
            results.append(res)
            failed_count += 1
            continue

        if block_reserved_example_domains and _is_reserved_example_email(draft.recipient_email):
            res = DispatchResult(
                draft_id=draft.id,
                application_id=draft.application_id,
                job_id=job_id,
                recipient_email=draft.recipient_email,
                email_type=draft.email_type,
                delivery_mode="SMTP",
                dispatch_status="FAILED",
                smtp_response=None,
                error_message=(
                    f"Blocked live SMTP delivery to reserved synthetic domain '{draft.recipient_email}'. "
                    "Use DRY_RUN for synthetic demo profiles."
                ),
                dispatched_by=clean_actor,
                dispatched_at=now,
            )
            db.log_email_dispatch(res)
            results.append(res)
            failed_count += 1
            continue

        try:
            _send_via_gmail_smtp(
                smtp_host=resolved_config.smtp_host,
                smtp_port=resolved_config.smtp_port,
                use_tls=resolved_config.smtp_use_tls,
                sender_email=resolved_config.smtp_email,
                sender_password=resolved_config.smtp_password,
                recipient_email=draft.recipient_email,
                subject=draft.subject,
                body_text=draft.body_text,
                smtp_factory=smtp_factory,
            )
            res = DispatchResult(
                draft_id=draft.id,
                application_id=draft.application_id,
                job_id=job_id,
                recipient_email=draft.recipient_email,
                email_type=draft.email_type,
                delivery_mode="SMTP",
                dispatch_status="SENT",
                smtp_response=f"Sent via {resolved_config.smtp_host}:{resolved_config.smtp_port} from {resolved_config.smtp_email}",
                error_message=None,
                dispatched_by=clean_actor,
                dispatched_at=now,
            )
            db.log_email_dispatch(res)
            already_sent_smtp_keys.add(dedup_key)
            results.append(res)
            sent_count += 1
        except (smtplib.SMTPException, OSError) as exc:
            res = DispatchResult(
                draft_id=draft.id,
                application_id=draft.application_id,
                job_id=job_id,
                recipient_email=draft.recipient_email,
                email_type=draft.email_type,
                delivery_mode="SMTP",
                dispatch_status="FAILED",
                smtp_response=None,
                error_message=_sanitize_error(exc, resolved_config.smtp_password),
                dispatched_by=clean_actor,
                dispatched_at=now,
            )
            db.log_email_dispatch(res)
            results.append(res)
            failed_count += 1

    return DispatchBatchSummary(
        job_id=job_id,
        delivery_mode=delivery_mode,
        total_requested=len(target_draft_ids),
        sent_count=sent_count,
        failed_count=failed_count,
        blocked_duplicate_count=blocked_duplicate_count,
        blocked_unapproved_ids=blocked_unapproved_ids,
        blocked_on_hold_ids=blocked_on_hold_ids,
        results=results,
    )


class EmailDispatcher:
    """Service facade for DRY_RUN and Gmail TLS SMTP email dispatch."""

    def __init__(
        self,
        db: AutoHireDatabase,
        *,
        delivery_mode: DeliveryMode = "DRY_RUN",
        config: AppConfig | None = None,
        smtp_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.db = db
        self.delivery_mode = delivery_mode
        self.config = config
        self.smtp_factory = smtp_factory

    def dispatch(
        self,
        *,
        job_id: int,
        draft_ids: list[int] | None = None,
        hr_confirmed: bool = False,
        dispatched_by: str = "hr_recruiter",
    ) -> DispatchBatchSummary:
        return dispatch_approved_emails(
            self.db,
            job_id=job_id,
            draft_ids=draft_ids,
            delivery_mode=self.delivery_mode,
            hr_confirmed=hr_confirmed,
            dispatched_by=dispatched_by,
            config=self.config,
            smtp_factory=self.smtp_factory,
        )
