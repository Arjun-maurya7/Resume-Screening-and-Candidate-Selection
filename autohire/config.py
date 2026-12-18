"""Runtime configuration loader for AutoHire AI."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_VALID_RAG_MODES = ("Generic RAG", "RAG Fusion")
_VALID_EMAIL_MODES = ("DRY_RUN", "SMTP")


def _resolve_path(raw_value: str | Path, *, allow_memory: bool = False) -> Path:
    """Resolve relative filesystem paths against PROJECT_ROOT while preserving ':memory:'."""
    text = str(raw_value).strip()
    if allow_memory and text == ":memory:":
        return Path(":memory:")
    candidate = Path(text)
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


def _parse_bool(raw_value: Any, default: bool = True) -> bool:
    if isinstance(raw_value, bool):
        return raw_value
    if raw_value is None:
        return default
    text = str(raw_value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _parse_int(raw_value: Any, default: int) -> int:
    try:
        return int(str(raw_value).strip())
    except (TypeError, ValueError):
        return default


def _parse_float(raw_value: Any, default: float) -> float:
    try:
        return float(str(raw_value).strip())
    except (TypeError, ValueError):
        return default


class AppConfig(BaseModel):
    """Typed, validated configuration for AutoHire AI."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    project_root: Path = PROJECT_ROOT
    data_path: Path = Field(default_factory=lambda: _resolve_path("./data/supplementary-data/pdf-resumes.csv"))
    faiss_path: Path = Field(default_factory=lambda: _resolve_path("./vectorstore-pdf"))
    autohire_faiss_path: Path = Field(default_factory=lambda: _resolve_path("./vectorstore-autohire"))
    sqlite_db_path: Path = Field(default_factory=lambda: _resolve_path("./data/autohire.db", allow_memory=True))
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    rag_mode_default: Literal["Generic RAG", "RAG Fusion"] = "RAG Fusion"
    rag_top_k_chunks: int = Field(default=15, ge=1)

    email_mode: Literal["DRY_RUN", "SMTP"] = "DRY_RUN"
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_use_tls: bool = True
    smtp_email: str = ""
    smtp_password: str = ""
    smtp_sender_name: str = "AutoHire AI Recruiting Team"

    @property
    def smtp_configured(self) -> bool:
        """Return True only when required Gmail SMTP credentials are populated."""
        return bool(self.smtp_host.strip() and self.smtp_email.strip() and self.smtp_password.strip())


def load_config(overrides: Mapping[str, Any] | None = None) -> AppConfig:
    """Load configuration from `.env` + environment variables with optional test overrides."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    env: dict[str, Any] = dict(os.environ)
    override_map: dict[str, Any] = {}
    if overrides:
        for key, value in overrides.items():
            override_map[key] = value
            override_map[key.upper()] = value
            env[key] = value
            env[key.upper()] = value

    def _get(env_key: str, field_key: str, default: Any, *, allow_empty_env: bool = False) -> Any:
        if field_key in override_map and override_map[field_key] is not None:
            return override_map[field_key]
        if env_key in override_map and override_map[env_key] is not None:
            return override_map[env_key]
        if field_key in env and env[field_key] is not None:
            return env[field_key]
        if env_key in env and env[env_key] is not None:
            if allow_empty_env or str(env[env_key]).strip() != "":
                return env[env_key]
        return default

    raw_rag_mode = str(_get("RAG_MODE_DEFAULT", "rag_mode_default", "RAG Fusion")).strip()
    rag_mode: Literal["Generic RAG", "RAG Fusion"] = (
        raw_rag_mode if raw_rag_mode in _VALID_RAG_MODES else "RAG Fusion"  # type: ignore[assignment]
    )

    raw_email_mode = str(_get("EMAIL_MODE", "email_mode", "DRY_RUN")).strip().upper()
    email_mode: Literal["DRY_RUN", "SMTP"] = (
        raw_email_mode if raw_email_mode in _VALID_EMAIL_MODES else "DRY_RUN"  # type: ignore[assignment]
    )

    return AppConfig(
        project_root=PROJECT_ROOT,
        data_path=_resolve_path(_get("DATA_PATH", "data_path", "./data/supplementary-data/pdf-resumes.csv")),
        faiss_path=_resolve_path(_get("FAISS_PATH", "faiss_path", "./vectorstore-pdf")),
        autohire_faiss_path=_resolve_path(
            _get("AUTOHIRE_FAISS_PATH", "autohire_faiss_path", "./vectorstore-autohire")
        ),
        sqlite_db_path=_resolve_path(
            _get("SQLITE_DB_PATH", "sqlite_db_path", "./data/autohire.db"),
            allow_memory=True,
        ),
        embedding_model=str(_get("EMBEDDING_MODEL", "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")).strip(),
        openai_api_key=str(_get("OPENAI_API_KEY", "openai_api_key", "", allow_empty_env=True)).strip(),
        openai_model=str(_get("OPENAI_MODEL", "openai_model", "gpt-4o-mini")).strip(),
        openai_temperature=_parse_float(_get("OPENAI_TEMPERATURE", "openai_temperature", 0.1), 0.1),
        rag_mode_default=rag_mode,
        rag_top_k_chunks=max(1, _parse_int(_get("RAG_TOP_K_CHUNKS", "rag_top_k_chunks", 15), 15)),
        email_mode=email_mode,
        smtp_host=str(_get("SMTP_HOST", "smtp_host", "smtp.gmail.com")).strip(),
        smtp_port=_parse_int(_get("SMTP_PORT", "smtp_port", 587), 587),
        smtp_use_tls=_parse_bool(_get("SMTP_USE_TLS", "smtp_use_tls", True), True),
        smtp_email=str(_get("SMTP_EMAIL", "smtp_email", "", allow_empty_env=True)).strip(),
        smtp_password=str(_get("SMTP_PASSWORD", "smtp_password", "", allow_empty_env=True)).strip(),
        smtp_sender_name=str(_get("SMTP_SENDER_NAME", "smtp_sender_name", "AutoHire AI Recruiting Team")).strip(),
    )
