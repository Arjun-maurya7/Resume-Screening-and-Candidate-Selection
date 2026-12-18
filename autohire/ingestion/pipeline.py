"""SQLite persistence pipeline and standardized DataFrame conversion for ingested applications."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from autohire.db import AutoHireDatabase
from autohire.schemas import ApplicantRecord, IngestionReport

STANDARD_DATAFRAME_COLUMNS: list[str] = [
    "ID",
    "Resume",
    "application_id",
    "candidate_id",
    "full_name",
    "email",
    "applied_role",
    "source_type",
]


def persist_applications(
    db: AutoHireDatabase,
    report_or_records: IngestionReport | Sequence[ApplicantRecord],
    *,
    job_id: int | None = None,
) -> IngestionReport:
    """Persist normalized ApplicantRecords into SQLite and attach database IDs."""
    if isinstance(report_or_records, IngestionReport):
        records = list(report_or_records.records)
        total_rows = report_or_records.total_rows
        prior_skipped = report_or_records.skipped_duplicates
        warnings = list(report_or_records.warnings)
    else:
        records = list(report_or_records)
        total_rows = len(records)
        prior_skipped = 0
        warnings = []

    ingested_count = 0
    db_duplicates = 0

    for record in records:
        candidate_id, application_id, created = db.upsert_candidate_and_application(
            record,
            job_id=job_id,
        )
        record.candidate_id = candidate_id
        record.application_id = application_id
        if created:
            ingested_count += 1
        else:
            db_duplicates += 1

    missing_email_count = sum(1 for rec in records if not rec.has_valid_email)

    return IngestionReport(
        total_rows=total_rows,
        ingested_count=ingested_count,
        skipped_duplicates=prior_skipped + db_duplicates,
        missing_email_count=missing_email_count,
        warnings=warnings,
        records=records,
    )


def _optional_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _record_to_row(item: ApplicantRecord | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(item, ApplicantRecord):
        return {
            "ID": str(item.external_applicant_id),
            "Resume": item.resume_text,
            "application_id": item.application_id,
            "candidate_id": item.candidate_id,
            "full_name": item.full_name,
            "email": item.email,
            "applied_role": item.applied_role,
            "source_type": item.source_type,
        }

    if isinstance(item, Mapping):
        ext_id = item.get("external_applicant_id")
        if ext_id is None:
            ext_id = item.get("ID")
        if ext_id is None or str(ext_id).strip() == "":
            raise ValueError("Application mapping must provide 'external_applicant_id' or 'ID'.")

        resume_text = item.get("resume_text")
        if resume_text is None:
            resume_text = item.get("Resume")
        if resume_text is None or str(resume_text).strip() == "":
            raise ValueError("Application mapping must provide 'resume_text' or 'Resume'.")

        raw_app_id = item["application_id"] if "application_id" in item else item.get("id")
        return {
            "ID": str(ext_id).strip(),
            "Resume": str(resume_text),
            "application_id": _optional_int(raw_app_id),
            "candidate_id": _optional_int(item.get("candidate_id")),
            "full_name": item.get("full_name"),
            "email": item.get("email"),
            "applied_role": item.get("applied_role"),
            "source_type": item.get("source_type"),
        }

    raise TypeError(f"Unsupported application entry type: {type(item)!r}")


def applications_to_dataframe(
    records_or_applications: Sequence[ApplicantRecord | Mapping[str, Any]],
) -> pd.DataFrame:
    """Convert ApplicantRecords or SQLite application rows to the standardized DataFrame."""
    rows = [_record_to_row(item) for item in records_or_applications]
    if not rows:
        return pd.DataFrame(columns=STANDARD_DATAFRAME_COLUMNS)

    # Keep nullable integer IDs in object dtype so mixed [int, None] values do not coerce to float.
    data = {
        col: (
            pd.Series([row[col] for row in rows], dtype=object)
            if col in ("application_id", "candidate_id")
            else [row[col] for row in rows]
        )
        for col in STANDARD_DATAFRAME_COLUMNS
    }
    df = pd.DataFrame(data, columns=STANDARD_DATAFRAME_COLUMNS)
    df["ID"] = df["ID"].astype(str)
    return df
