"""Public Google Sheets CSV export URL conversion and ingestion."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

import httpx

from autohire.ingestion.csv_ingestor import ingest_csv
from autohire.schemas import IngestionReport

_SHEET_PATH_RE = re.compile(r"^/spreadsheets/(?:u/\d+/)?d/([A-Za-z0-9_-]+)(?:/|$)")
_FRAGMENT_GID_RE = re.compile(r"(?:^|[&#])gid=(\d+)")


class InvalidGoogleSheetUrlError(ValueError):
    """Raised when a Google Sheets URL is malformed or does not point to docs.google.com."""


class SheetAccessError(RuntimeError):
    """Raised when fetching a Google Sheet fails due to permissions, HTTP errors, or HTML redirects."""


def build_google_sheet_csv_url(sheet_url: str) -> str:
    """Validate a Google Sheets URL and convert it to a direct CSV export URL."""
    raw = (sheet_url or "").strip()
    if not raw:
        raise InvalidGoogleSheetUrlError("Google Sheet URL cannot be empty.")

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"} or parsed.netloc.lower() != "docs.google.com":
        raise InvalidGoogleSheetUrlError(
            "Invalid Google Sheet URL. Expected a 'https://docs.google.com/spreadsheets/d/<SHEET_ID>/...' link."
        )

    match = _SHEET_PATH_RE.match(parsed.path)
    if not match:
        raise InvalidGoogleSheetUrlError(
            "Could not locate '/spreadsheets/d/<SHEET_ID>' in the provided Google Sheets URL."
        )

    sheet_id = match.group(1)
    query_params = parse_qs(parsed.query)
    gid = query_params.get("gid", [None])[0]
    if not gid and parsed.fragment:
        frag_params = parse_qs(parsed.fragment)
        gid = frag_params.get("gid", [None])[0]
        if not gid:
            frag_match = _FRAGMENT_GID_RE.search(parsed.fragment)
            if frag_match:
                gid = frag_match.group(1)

    export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv"
    if gid and str(gid).strip():
        export_url = f"{export_url}&gid={str(gid).strip()}"
    return export_url


def _is_html_response(response: httpx.Response) -> bool:
    content_type = (response.headers.get("content-type") or "").lower()
    if "text/html" in content_type or "application/xhtml" in content_type:
        return True
    final_url = str(getattr(response, "url", "") or "").lower()
    if "accounts.google.com" in final_url or "servicelogin" in final_url:
        return True
    body_prefix = response.text[:512].lstrip().lower()
    return body_prefix.startswith("<!doctype html") or body_prefix.startswith("<html")


def ingest_google_sheet(
    sheet_url: str,
    *,
    default_applied_role: str | None = None,
    timeout_seconds: float = 10.0,
    http_client: httpx.Client | None = None,
) -> IngestionReport:
    """Fetch a publicly shared Google Sheet as CSV and parse it into ApplicantRecords."""
    export_url = build_google_sheet_csv_url(sheet_url)

    try:
        if http_client is not None:
            response = http_client.get(export_url, follow_redirects=True, timeout=timeout_seconds)
        else:
            with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
                response = client.get(export_url)
    except httpx.TimeoutException as exc:
        raise SheetAccessError(
            f"Timed out after {timeout_seconds}s while fetching Google Sheet '{sheet_url}'."
        ) from exc
    except httpx.HTTPError as exc:
        raise SheetAccessError(f"Failed to fetch Google Sheet '{sheet_url}': {exc}") from exc

    if response.status_code >= 400:
        raise SheetAccessError(
            f"Google Sheet returned HTTP {response.status_code}. "
            "Ensure link sharing is set to 'Anyone with the link can view', or upload a CSV file instead."
        )

    if _is_html_response(response):
        raise SheetAccessError(
            "Google Sheet returned an HTML sign-in or access-denied page instead of CSV data. "
            "Make sure the sheet is publicly readable ('Anyone with the link can view')."
        )

    report = ingest_csv(
        response.content,
        filename=sheet_url,
        default_applied_role=default_applied_role,
    )

    tagged_records = [
        record.model_copy(
            update={
                "source_type": "GOOGLE_SHEETS",
                "source_ref": sheet_url,
                "resume_metadata": {
                    **record.resume_metadata,
                    "sheet_export_url": export_url,
                },
            }
        )
        for record in report.records
    ]

    return report.model_copy(update={"records": tagged_records})
