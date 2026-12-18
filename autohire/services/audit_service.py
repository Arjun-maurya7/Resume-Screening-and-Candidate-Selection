"""Delivery audit query and UTF-8 CSV report export service."""

from __future__ import annotations

import csv
import io
from typing import Any

from autohire.db import AutoHireDatabase

AUDIT_CSV_COLUMNS = [
    "log_id",
    "dispatched_at",
    "job_id",
    "job_title",
    "application_id",
    "external_applicant_id",
    "candidate_name",
    "recipient_email",
    "email_type",
    "delivery_mode",
    "dispatch_status",
    "smtp_response",
    "error_message",
    "dispatched_by",
]


def get_delivery_audit_logs(
    db: AutoHireDatabase,
    *,
    job_id: int | None = None,
    delivery_mode: str | None = None,
    dispatch_status: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch chronological email dispatch audit logs."""
    return db.list_dispatch_logs(
        job_id=job_id,
        delivery_mode=delivery_mode,
        dispatch_status=dispatch_status,
    )


def export_delivery_audit_csv(
    db: AutoHireDatabase,
    *,
    job_id: int | None = None,
    delivery_mode: str | None = None,
    dispatch_status: str | None = None,
) -> bytes:
    """Serialize delivery audit logs into downloadable UTF-8 CSV bytes."""
    rows = get_delivery_audit_logs(
        db,
        job_id=job_id,
        delivery_mode=delivery_mode,
        dispatch_status=dispatch_status,
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=AUDIT_CSV_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "log_id": row["id"],
                "dispatched_at": row["dispatched_at"],
                "job_id": row["job_id"],
                "job_title": row.get("job_title") or "",
                "application_id": row["application_id"],
                "external_applicant_id": row.get("external_applicant_id") or "",
                "candidate_name": row.get("full_name") or "",
                "recipient_email": row["recipient_email"],
                "email_type": row["email_type"],
                "delivery_mode": row["delivery_mode"],
                "dispatch_status": row["dispatch_status"],
                "smtp_response": row.get("smtp_response") or "",
                "error_message": row.get("error_message") or "",
                "dispatched_by": row.get("dispatched_by") or "",
            }
        )
    return buffer.getvalue().encode("utf-8")
