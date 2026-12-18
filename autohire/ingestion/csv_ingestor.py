"""CSV ingestion supporting Google Form exports, legacy [ID, Resume] CSVs, and custom column maps."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from autohire.ingestion.pdf_ingestor import extract_metadata_from_text
from autohire.schemas import ApplicantRecord, IngestionReport, compute_sha256, is_valid_email

_MIN_RESUME_CHARS = 10

_CANONICAL_ALIASES: dict[str, set[str]] = {
    "external_applicant_id": {
        "id",
        "applicant id",
        "applicantid",
        "candidate id",
        "candidateid",
        "external applicant id",
        "app id",
    },
    "full_name": {
        "name",
        "full name",
        "fullname",
        "candidate name",
        "applicant name",
    },
    "email": {
        "email",
        "email address",
        "e mail",
        "e mail address",
        "mail",
        "candidate email",
        "applicant email",
    },
    "phone": {
        "phone",
        "phone number",
        "mobile",
        "mobile number",
        "tel",
        "telephone",
        "contact",
        "contact number",
    },
    "applied_role": {
        "role",
        "applied role",
        "category",
        "position",
        "job title",
        "target role",
        "applied position",
    },
    "resume_text": {
        "resume",
        "resume text",
        "cv",
        "cv text",
        "resume body",
        "profile",
    },
}


class CsvSchemaError(ValueError):
    """Raised when required columns (such as Resume) cannot be resolved in a CSV."""


class CsvParseError(ValueError):
    """Raised when a CSV input cannot be read, decoded, or parsed."""


def _normalize_header(header: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(header).strip().lower()).strip()


def _resolve_target_field(name: str) -> str | None:
    normalized = _normalize_header(name)
    if normalized in {"external applicant id", "external_applicant_id"}:
        return "external_applicant_id"
    if normalized in {"full name", "full_name"}:
        return "full_name"
    if normalized in {"applied role", "applied_role"}:
        return "applied_role"
    if normalized in {"resume text", "resume_text"}:
        return "resume_text"
    for canonical, aliases in _CANONICAL_ALIASES.items():
        if normalized == _normalize_header(canonical) or normalized in aliases:
            return canonical
    return None


def _match_df_column(raw_name: str, columns: list[str]) -> str | None:
    if raw_name in columns:
        return raw_name
    norm_target = _normalize_header(raw_name)
    for col in columns:
        if _normalize_header(col) == norm_target:
            return col
    return None


def _resolve_columns(
    columns: list[str],
    column_map: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Map canonical ApplicantRecord fields to actual DataFrame column headers."""
    resolved: dict[str, str] = {}

    if column_map:
        for key, value in column_map.items():
            # Support both {actual_col: canonical_or_alias} and {canonical_or_alias: actual_col}.
            actual_from_key = _match_df_column(str(key), columns)
            target_from_val = _resolve_target_field(str(value))
            if actual_from_key is not None and target_from_val is not None:
                resolved[target_from_val] = actual_from_key
                continue

            actual_from_val = _match_df_column(str(value), columns)
            target_from_key = _resolve_target_field(str(key))
            if actual_from_val is not None and target_from_key is not None:
                resolved[target_from_key] = actual_from_val

    for col in columns:
        norm = _normalize_header(col)
        for canonical, aliases in _CANONICAL_ALIASES.items():
            if canonical in resolved:
                continue
            if norm in aliases:
                resolved[canonical] = col

    if "resume_text" not in resolved:
        raise CsvSchemaError(
            f"Could not resolve a 'Resume' column in CSV headers {columns}. "
            "Include a 'Resume' column or provide an explicit column_map."
        )
    return resolved


def _read_csv_dataframe(csv_source: bytes | str | Path, filename: str) -> tuple[pd.DataFrame, str]:
    effective_filename = filename

    if isinstance(csv_source, Path):
        if effective_filename == "uploaded.csv":
            effective_filename = csv_source.name
        try:
            raw_bytes = csv_source.read_bytes()
        except OSError as exc:
            raise CsvParseError(f"Failed to read CSV file '{csv_source}': {exc}") from exc
        text_source = raw_bytes
    elif isinstance(csv_source, (bytes, bytearray)):
        text_source = bytes(csv_source)
    elif isinstance(csv_source, str):
        if "\n" not in csv_source and "\r" not in csv_source and len(csv_source) < 512:
            candidate_path = Path(csv_source)
            if candidate_path.is_file():
                if effective_filename == "uploaded.csv":
                    effective_filename = candidate_path.name
                try:
                    text_source = candidate_path.read_bytes()
                except OSError as exc:
                    raise CsvParseError(f"Failed to read CSV file '{csv_source}': {exc}") from exc
            else:
                text_source = csv_source
        else:
            text_source = csv_source
    else:
        raise CsvParseError(f"Unsupported CSV source type: {type(csv_source)!r}")

    if isinstance(text_source, bytes):
        if not text_source.strip():
            raise CsvParseError(f"CSV '{effective_filename}' is empty.")
        try:
            csv_text = text_source.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise CsvParseError(f"CSV '{effective_filename}' is not valid UTF-8: {exc}") from exc
    else:
        csv_text = text_source.lstrip("\ufeff")
        if not csv_text.strip():
            raise CsvParseError(f"CSV '{effective_filename}' is empty.")

    try:
        df = pd.read_csv(
            io.StringIO(csv_text),
            dtype=str,
            keep_default_na=False,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, csv.Error, ValueError) as exc:
        raise CsvParseError(f"Failed to parse CSV '{effective_filename}': {exc}") from exc

    if len(df.columns) == 0:
        raise CsvParseError(f"CSV '{effective_filename}' contains no columns.")

    # Strip outer whitespace from column names while preserving unique order.
    df.columns = [str(col).strip() for col in df.columns]
    return df, effective_filename


def _clean_cell(row: Mapping[str, Any], col_name: str | None) -> str | None:
    if not col_name:
        return None
    raw = row.get(col_name, "")
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned or None


def ingest_csv(
    csv_source: bytes | str | Path,
    *,
    filename: str = "uploaded.csv",
    default_applied_role: str | None = None,
    column_map: Mapping[str, str] | None = None,
) -> IngestionReport:
    """Ingest Google Form or legacy [ID, Resume] CSV applications into ApplicantRecords."""
    df, effective_filename = _read_csv_dataframe(csv_source, filename)
    resolved = _resolve_columns(list(df.columns), column_map=column_map)

    clean_default_role = (
        default_applied_role.strip() if default_applied_role and default_applied_role.strip() else None
    )
    mapped_cols = set(resolved.values())

    records: list[ApplicantRecord] = []
    warnings: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    skipped_duplicates = 0
    missing_email_count = 0

    for idx, row in enumerate(df.to_dict(orient="records"), start=1):
        resume_col = resolved["resume_text"]
        raw_resume = str(row.get(resume_col, "") or "").strip()
        if len(raw_resume) < _MIN_RESUME_CHARS:
            warnings.append(
                f"Row {idx}: Resume text is empty or too short (< {_MIN_RESUME_CHARS} chars); skipped."
            )
            continue

        resume_sha256 = compute_sha256(raw_resume)
        raw_id = _clean_cell(row, resolved.get("external_applicant_id"))
        external_id = raw_id if raw_id else f"CSV-{resume_sha256[:8].upper()}"

        dedup_key = (external_id, resume_sha256)
        if dedup_key in seen_keys:
            skipped_duplicates += 1
            warnings.append(f"Row {idx} ({external_id}): Duplicate resume skipped.")
            continue
        seen_keys.add(dedup_key)

        csv_name = _clean_cell(row, resolved.get("full_name"))
        csv_email = _clean_cell(row, resolved.get("email"))
        csv_phone = _clean_cell(row, resolved.get("phone"))
        csv_role = _clean_cell(row, resolved.get("applied_role"))

        if csv_name is None or csv_email is None or csv_phone is None:
            fallback_meta = extract_metadata_from_text(raw_resume, fallback_name=None)
        else:
            fallback_meta = {"full_name": None, "email": None, "phone": None}

        full_name = csv_name or fallback_meta["full_name"]
        email = csv_email or fallback_meta["email"]
        phone = csv_phone or fallback_meta["phone"]
        applied_role = csv_role or clean_default_role

        if not is_valid_email(email):
            missing_email_count += 1
            warnings.append(f"Row {idx} ({external_id}): Missing or invalid email address.")

        extra_fields = {
            col: str(val).strip()
            for col, val in row.items()
            if col not in mapped_cols and str(val).strip()
        }
        metadata: dict[str, Any] = {
            "filename": effective_filename,
            "row_number": idx,
        }
        if extra_fields:
            metadata["extra_fields"] = extra_fields

        records.append(
            ApplicantRecord(
                external_applicant_id=external_id,
                full_name=full_name,
                email=email,
                phone=phone,
                applied_role=applied_role,
                source_type="CSV",
                source_ref=effective_filename,
                resume_text=raw_resume,
                resume_sha256=resume_sha256,
                resume_metadata=metadata,
            )
        )

    return IngestionReport(
        total_rows=len(df),
        ingested_count=len(records),
        skipped_duplicates=skipped_duplicates,
        missing_email_count=missing_email_count,
        warnings=warnings,
        records=records,
    )
