"""Bulk PDF ingestion and deterministic resume metadata extraction."""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from pathlib import Path

import pypdf

from autohire.schemas import ApplicantRecord, IngestionReport, compute_sha256, is_valid_email

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_NAME_LINE_RE = re.compile(
    r"^\s*(?:full\s+name|candidate\s+name|applicant\s+name|name)\s*[:\-]\s*([^\r\n]+)",
    re.IGNORECASE | re.MULTILINE,
)
_NAME_STOP_SPLIT_RE = re.compile(
    r"\s+(?:email|e-mail|phone|tel|telephone|mobile|address|location|role|visa)\s*:|[|•▪◼]",
    re.IGNORECASE,
)
_LABELED_PHONE_RE = re.compile(
    r"(?:phone|ph|tel|telephone|mobile|cell|contact)\s*(?:no\.?|number)?\s*[:\-]\s*([+\d(][\d\s().\-]{6,22}\d)",
    re.IGNORECASE,
)
_GENERIC_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{2,4}\)[\s.\-]?|\d{3}[\s.\-])\d{3,4}[\s.\-]?\d{4}(?!\d)"
)
_MIN_NON_WHITESPACE_CHARS = 20


class PdfExtractionError(ValueError):
    """Raised when a PDF stream is corrupt, encrypted, unreadable, or lacks selectable text."""


def _clean_fallback_name(fallback_name: str | None) -> str | None:
    """Derive a human-readable candidate name from a filename stem or fallback string."""
    if fallback_name is None:
        return None
    raw = str(fallback_name).strip()
    if not raw:
        return None

    # Strip known document extensions without truncating dotted names like "John.Doe".
    if raw.lower().endswith((".pdf", ".csv", ".txt", ".docx", ".doc")):
        raw = Path(raw).stem

    cleaned = re.sub(r"[_.\-]+", " ", raw)
    cleaned = re.sub(
        r"^(?:resume|cv|curriculum\s+vitae)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"(?:\s+(?:resume|cv|curriculum\s+vitae|profile)(?:\s*\d+)?)+$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = " ".join(cleaned.split()).strip(" ,.-")
    if not cleaned:
        return None
    # Guard against filenames like "Resume_8.pdf" collapsing to empty or bare digits.
    if cleaned.isdigit():
        return None
    return cleaned


def _extract_email(resume_text: str) -> str | None:
    for match in _EMAIL_RE.finditer(resume_text):
        candidate = match.group(0).strip(".,;:<>()[]{}\"'").lower()
        if is_valid_email(candidate):
            return candidate
    return None


def _extract_phone(resume_text: str) -> str | None:
    for pattern, min_digits in ((_LABELED_PHONE_RE, 7), (_GENERIC_PHONE_RE, 10)):
        for match in pattern.finditer(resume_text):
            raw_phone = " ".join(match.group(match.lastindex or 0).split()).strip(".,;: ")
            digit_count = sum(ch.isdigit() for ch in raw_phone)
            if min_digits <= digit_count <= 15:
                return raw_phone
    return None


def _extract_name(resume_text: str, fallback_name: str | None) -> str | None:
    for match in _NAME_LINE_RE.finditer(resume_text):
        raw_line = match.group(1).strip()
        candidate = _NAME_STOP_SPLIT_RE.split(raw_line, maxsplit=1)[0].strip(" ,;:-")
        candidate = " ".join(candidate.split())
        if candidate and "@" not in candidate and len(candidate) <= 100 and any(ch.isalpha() for ch in candidate):
            return candidate
    return _clean_fallback_name(fallback_name)


def extract_metadata_from_text(
    resume_text: str,
    fallback_name: str | None = None,
) -> dict[str, str | None]:
    """Extract email, phone, and full_name deterministically from resume text."""
    text = resume_text or ""
    return {
        "email": _extract_email(text),
        "phone": _extract_phone(text),
        "full_name": _extract_name(text, fallback_name),
    }


def parse_single_pdf(filename: str, pdf_bytes: bytes) -> tuple[str, int]:
    """Extract plain text and page count from a single PDF byte payload."""
    if not pdf_bytes:
        raise PdfExtractionError(f"PDF '{filename}' is empty (0 bytes).")

    try:
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise PdfExtractionError(f"PDF '{filename}' could not be read: {exc}") from exc

    if reader.is_encrypted:
        raise PdfExtractionError(f"PDF '{filename}' is encrypted and cannot be extracted.")

    try:
        pages = list(reader.pages)
        page_texts = [(page.extract_text() or "") for page in pages]
    except Exception as exc:
        raise PdfExtractionError(f"PDF '{filename}' failed during text extraction: {exc}") from exc

    extracted_text = "\n".join(page_texts).strip()
    non_whitespace_len = len("".join(extracted_text.split()))
    if non_whitespace_len < _MIN_NON_WHITESPACE_CHARS:
        raise PdfExtractionError(
            f"PDF '{filename}' has insufficient selectable text ({non_whitespace_len} chars; "
            f"minimum {_MIN_NON_WHITESPACE_CHARS} required)."
        )

    return extracted_text, len(pages)


def _load_pdf_item(item: tuple[str, bytes] | Path) -> tuple[str, bytes]:
    if isinstance(item, (Path, str)):
        path = Path(item)
        return path.name, path.read_bytes()
    if isinstance(item, tuple) and len(item) == 2:
        filename, raw_bytes = item
        return str(filename), bytes(raw_bytes)
    raise TypeError(f"Unsupported PDF input entry: {type(item)!r}")


def ingest_pdfs(
    pdf_inputs: Sequence[tuple[str, bytes] | Path],
    *,
    default_applied_role: str | None = None,
    id_prefix: str = "PDF",
) -> IngestionReport:
    """Ingest a batch of PDF byte streams or paths with per-file error isolation."""
    clean_prefix = (id_prefix or "PDF").strip() or "PDF"
    clean_role = default_applied_role.strip() if default_applied_role and default_applied_role.strip() else None

    records: list[ApplicantRecord] = []
    warnings: list[str] = []
    seen_keys: set[tuple[str, str]] = set()
    skipped_duplicates = 0
    missing_email_count = 0

    for item in pdf_inputs:
        display_name = str(item.name if isinstance(item, Path) else item[0] if isinstance(item, tuple) else item)
        try:
            display_name, pdf_bytes = _load_pdf_item(item)
            text, page_count = parse_single_pdf(display_name, pdf_bytes)
        except OSError as exc:
            warnings.append(f"{display_name}: Failed to read file ({exc}).")
            continue
        except PdfExtractionError as exc:
            warnings.append(str(exc))
            continue

        resume_sha256 = compute_sha256(text)
        external_id = f"{clean_prefix}-{resume_sha256[:8].upper()}"
        dedup_key = (external_id, resume_sha256)
        if dedup_key in seen_keys:
            skipped_duplicates += 1
            warnings.append(f"{display_name}: Duplicate resume skipped ({external_id}).")
            continue
        seen_keys.add(dedup_key)

        metadata = extract_metadata_from_text(text, fallback_name=Path(display_name).stem)
        email = metadata["email"]
        if not is_valid_email(email):
            missing_email_count += 1
            warnings.append(f"{display_name} ({external_id}): Missing valid email address.")

        records.append(
            ApplicantRecord(
                external_applicant_id=external_id,
                full_name=metadata["full_name"],
                email=email,
                phone=metadata["phone"],
                applied_role=clean_role,
                source_type="PDF_BULK",
                source_ref=display_name,
                resume_text=text,
                resume_sha256=resume_sha256,
                resume_metadata={
                    "filename": display_name,
                    "page_count": page_count,
                },
            )
        )

    return IngestionReport(
        total_rows=len(pdf_inputs),
        ingested_count=len(records),
        skipped_duplicates=skipped_duplicates,
        missing_email_count=missing_email_count,
        warnings=warnings,
        records=records,
    )
