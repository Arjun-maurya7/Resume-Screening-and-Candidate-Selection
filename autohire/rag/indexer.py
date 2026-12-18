"""FAISS vectorstore builder and loader wrapping `demo/ingest_data.py`."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import DistanceStrategy

from autohire.compat import register_legacy_langchain_aliases
from autohire.config import PROJECT_ROOT
from autohire.db import AutoHireDatabase
from autohire.ingestion.pipeline import STANDARD_DATAFRAME_COLUMNS, applications_to_dataframe
from autohire.schemas import ApplicantRecord

register_legacy_langchain_aliases()

_DEMO_DIR = str((PROJECT_ROOT / "demo").resolve())
if _DEMO_DIR not in sys.path:
    sys.path.insert(0, _DEMO_DIR)

from ingest_data import ingest as demo_ingest  # noqa: E402


def get_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> HuggingFaceEmbeddings:
    """Instantiate CPU HuggingFaceEmbeddings compatible with existing demo vectorstores."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
    )


def _normalize_dataframe_input(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=STANDARD_DATAFRAME_COLUMNS)

    if "ID" in df.columns and "Resume" in df.columns:
        normalized = df.copy()
        normalized["ID"] = normalized["ID"].astype(str).str.strip()
        normalized["Resume"] = normalized["Resume"].astype(str)
        for col in STANDARD_DATAFRAME_COLUMNS:
            if col not in normalized.columns:
                normalized[col] = None
        extra_cols = [c for c in normalized.columns if c not in STANDARD_DATAFRAME_COLUMNS]
        return normalized[STANDARD_DATAFRAME_COLUMNS + extra_cols]

    return applications_to_dataframe(df.to_dict(orient="records"))


def load_faiss_index(index_path: Path | str, embedding_model: Any) -> FAISS:
    """Load a persisted cosine FAISS vectorstore from disk."""
    return FAISS.load_local(
        str(index_path),
        embedding_model,
        distance_strategy=DistanceStrategy.COSINE,
        allow_dangerous_deserialization=True,
    )


def build_faiss_index(
    records_or_applications: Sequence[ApplicantRecord | Mapping[str, Any]] | pd.DataFrame,
    *,
    embedding_model: Any | None = None,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    persist_path: Path | str | None = None,
    existing_index_path: Path | str | None = None,
    db: AutoHireDatabase | None = None,
) -> tuple[FAISS, pd.DataFrame]:
    """Build or incrementally update a cosine FAISS index via `demo/ingest_data.py`."""
    if isinstance(records_or_applications, pd.DataFrame):
        df = _normalize_dataframe_input(records_or_applications)
    else:
        df = applications_to_dataframe(records_or_applications)

    if df.empty:
        raise ValueError("Cannot build FAISS index from empty applications.")

    resolved_emb = (
        embedding_model if embedding_model is not None else get_embedding_model(embedding_model_name)
    )
    vectorstore = demo_ingest(df, "Resume", resolved_emb)

    if existing_index_path is not None:
        existing_dir = Path(existing_index_path)
        if (existing_dir / "index.faiss").exists() and (existing_dir / "index.pkl").exists():
            existing_vs = load_faiss_index(existing_dir, resolved_emb)
            vectorstore.merge_from(existing_vs)

    if persist_path is not None:
        persist_dir = Path(persist_path)
        persist_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(persist_dir))

    if db is not None and "application_id" in df.columns:
        app_ids = [
            int(val)
            for val in df["application_id"].tolist()
            if val is not None and not pd.isna(val)
        ]
        if app_ids:
            db.mark_applications_indexed(app_ids, indexed=True)

    return vectorstore, df
