"""Application ingestion subpackage (CSV, bulk PDF, public Google Sheets)."""

from autohire.ingestion.csv_ingestor import CsvParseError, CsvSchemaError, ingest_csv
from autohire.ingestion.pdf_ingestor import (
    PdfExtractionError,
    extract_metadata_from_text,
    ingest_pdfs,
    parse_single_pdf,
)
from autohire.ingestion.pipeline import applications_to_dataframe, persist_applications
from autohire.ingestion.sheets_ingestor import (
    InvalidGoogleSheetUrlError,
    SheetAccessError,
    build_google_sheet_csv_url,
    ingest_google_sheet,
)

__all__ = [
    "CsvParseError",
    "CsvSchemaError",
    "InvalidGoogleSheetUrlError",
    "PdfExtractionError",
    "SheetAccessError",
    "applications_to_dataframe",
    "build_google_sheet_csv_url",
    "extract_metadata_from_text",
    "ingest_csv",
    "ingest_google_sheet",
    "ingest_pdfs",
    "parse_single_pdf",
    "persist_applications",
]
