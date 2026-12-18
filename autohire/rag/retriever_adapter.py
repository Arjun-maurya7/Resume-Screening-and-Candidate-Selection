"""Enhanced RAG & RAG Fusion retriever adapter wrapping `demo/retriever.py` and `demo/llm_agent.py`."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from typing import Any

import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage

from autohire.compat import register_legacy_langchain_aliases
from autohire.config import PROJECT_ROOT, load_config
from autohire.schemas import (
    CandidateEvidenceBundle,
    JDRubric,
    RAGMode,
    RetrievalBatchResult,
    RetrievedChunk,
)

register_legacy_langchain_aliases()

_DEMO_DIR = str(PROJECT_ROOT / "demo")
if _DEMO_DIR not in sys.path:
    sys.path.insert(0, _DEMO_DIR)

from llm_agent import ChatBot  # noqa: E402
from retriever import RAGRetriever  # noqa: E402

_NUMBERED_PREFIX_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")
_NUMBERED_SPLIT_RE = re.compile(r"(?m)(?=^\s*\d{1,2}[.)]\s+)")
_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•]\s+")
_HAS_NUMBERED_LINE_RE = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
_HAS_BULLET_LINE_RE = re.compile(r"(?m)^\s*[-*•]\s+")


def _clean_optional_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _clean_optional_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def rubric_to_search_query(rubric_or_query: JDRubric | str) -> str:
    """Format a `JDRubric` (or plain query string) into a clean retrieval query."""
    if isinstance(rubric_or_query, str):
        cleaned = rubric_or_query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be blank.")
        return cleaned

    if not isinstance(rubric_or_query, JDRubric):
        raise TypeError(f"Expected JDRubric or str, got {type(rubric_or_query).__name__}")

    lines: list[str] = [
        f"Role: {rubric_or_query.job_title}",
        f"Must-have skills: {', '.join(rubric_or_query.must_have_skills)}",
    ]
    if rubric_or_query.nice_to_have_skills:
        lines.append(f"Nice-to-have skills: {', '.join(rubric_or_query.nice_to_have_skills)}")
    if rubric_or_query.min_years_experience > 0:
        lines.append(f"Minimum experience: {rubric_or_query.min_years_experience:g} years")
    if rubric_or_query.required_qualifications:
        lines.append(f"Required qualifications: {'; '.join(rubric_or_query.required_qualifications)}")
    if rubric_or_query.evaluation_criteria:
        lines.append(f"Evaluation criteria: {'; '.join(rubric_or_query.evaluation_criteria)}")
    return "\n".join(lines)


def _normalize_subquestion_item(raw_item: str, *, strip_bullet: bool = False) -> str:
    lines = [line.strip() for line in raw_item.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    lines[0] = _NUMBERED_PREFIX_RE.sub("", lines[0]).strip()
    if strip_bullet:
        lines[0] = _BULLET_PREFIX_RE.sub("", lines[0]).strip()
    return "\n".join(line for line in lines if line)


def parse_subquestions(raw_subquestions: list[str] | str) -> list[str]:
    """Normalize `ChatBot.generate_subquestions()` output into clean ordered sub-queries."""
    if isinstance(raw_subquestions, str):
        initial_blocks = re.split(r"\r?\n\s*\r?\n", raw_subquestions.strip())
    elif isinstance(raw_subquestions, Iterable):
        initial_blocks = []
        for entry in raw_subquestions:
            text = str(entry).strip()
            if text:
                initial_blocks.extend(re.split(r"\r?\n\s*\r?\n", text))
    else:
        raise TypeError(f"Expected list[str] or str, got {type(raw_subquestions).__name__}")

    parsed: list[str] = []
    seen: set[str] = set()

    for block in initial_blocks:
        stripped_block = block.strip()
        if not stripped_block:
            continue

        if _HAS_NUMBERED_LINE_RE.search(stripped_block):
            candidates = [
                _normalize_subquestion_item(part)
                for part in _NUMBERED_SPLIT_RE.split(stripped_block)
                if part.strip()
            ]
        else:
            non_empty_lines = [line.strip() for line in stripped_block.splitlines() if line.strip()]
            is_header_with_bullets = (
                len(non_empty_lines) > 1
                and non_empty_lines[0].endswith(":")
                and any(_HAS_BULLET_LINE_RE.match(line) for line in non_empty_lines[1:])
            )
            if is_header_with_bullets:
                candidates = [_normalize_subquestion_item(stripped_block)]
            else:
                candidates = [
                    _normalize_subquestion_item(line, strip_bullet=True)
                    for line in non_empty_lines
                ]

        for candidate in candidates:
            if not candidate:
                continue
            dedup_key = candidate.lower()
            if dedup_key not in seen:
                seen.add(dedup_key)
                parsed.append(candidate)

    return parsed


class _ChatModelAdapter:
    """Adapts a mock `.invoke(...)` callable or runnable to return an `AIMessage` for `ChatBot`."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def invoke(self, messages: Any) -> AIMessage:
        response = self._inner.invoke(messages)
        if hasattr(response, "content"):
            content = response.content if isinstance(response.content, str) else str(response.content)
            return AIMessage(content=content)
        if isinstance(response, list):
            return AIMessage(content="\n".join(str(item) for item in response))
        return AIMessage(content=str(response))


def _generate_fusion_subquestions(
    base_query: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    llm: Any | None = None,
) -> list[str]:
    """Generate and normalize RAG Fusion sub-queries reusing `demo.llm_agent.ChatBot`."""
    if llm is not None:
        if hasattr(llm, "generate_subquestions") and callable(llm.generate_subquestions):
            raw_output = llm.generate_subquestions(base_query)
        elif hasattr(llm, "invoke") and callable(llm.invoke):
            chatbot = ChatBot.__new__(ChatBot)
            chatbot.llm = _ChatModelAdapter(llm)
            raw_output = chatbot.generate_subquestions(base_query)
        elif callable(llm):
            raw_output = llm(base_query)
            if hasattr(raw_output, "content"):
                raw_output = raw_output.content
        else:
            raise TypeError(f"Unsupported llm object for RAG Fusion subquestion generation: {type(llm).__name__}")
        return parse_subquestions(raw_output)

    config = load_config()
    resolved_key = (api_key if api_key is not None else config.openai_api_key).strip()
    if not resolved_key:
        raise ValueError(
            "OpenAI API key is required to generate RAG Fusion sub-questions when no llm is provided."
        )
    resolved_model = (model or config.openai_model).strip() or "gpt-4o-mini"
    chatbot = ChatBot(api_key=resolved_key, model=resolved_model)
    return parse_subquestions(chatbot.generate_subquestions(base_query))


class AutoHireRAGRetriever(RAGRetriever):
    """Pool-wide Small-to-Big retriever subclassing `demo.retriever.RAGRetriever`."""

    def __init__(self, vectorstore_db: FAISS, df: pd.DataFrame) -> None:
        if "ID" not in df.columns or "Resume" not in df.columns:
            raise ValueError("applications_df must contain at least 'ID' and 'Resume' columns.")
        super().__init__(vectorstore_db, df)
        self._pool_records, self._pool_order = self._build_pool_index(df)

    @staticmethod
    def _build_pool_index(df: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], list[str]]:
        pool_records: dict[str, dict[str, Any]] = {}
        pool_order: list[str] = []
        for _, row in df.iterrows():
            raw_id = row["ID"]
            if raw_id is None or pd.isna(raw_id):
                continue
            app_id = str(raw_id).strip()
            if not app_id or app_id in pool_records:
                continue
            resume_val = row["Resume"]
            resume_text = "" if pd.isna(resume_val) else str(resume_val)
            pool_records[app_id] = {
                "external_applicant_id": app_id,
                "application_id": _clean_optional_int(row["application_id"]) if "application_id" in df.columns else None,
                "full_name": _clean_optional_str(row["full_name"]) if "full_name" in df.columns else None,
                "email": _clean_optional_str(row["email"]) if "email" in df.columns else None,
                "applied_role": _clean_optional_str(row["applied_role"]) if "applied_role" in df.columns else None,
                "full_resume_text": resume_text,
            }
            pool_order.append(app_id)
        return pool_records, pool_order

    def _effective_chunk_k(self, chunk_k: int | None) -> int:
        pool_size = max(1, len(self._pool_order))
        requested = chunk_k if chunk_k is not None else max(50, pool_size * 4)
        requested = max(1, int(requested))

        index = getattr(self.vectorstore, "index", None)
        ntotal = getattr(index, "ntotal", None)
        if isinstance(ntotal, int):
            if ntotal <= 0:
                return 0
            return min(ntotal, requested)
        return requested

    @staticmethod
    def cosine_distance_to_similarity(distance_score: float) -> float:
        """Convert LangChain FAISS cosine L2 distance (`0..2`) to similarity (`0..1`)."""
        return round(max(0.0, 1.0 - float(distance_score) / 2.0), 6)

    def _collect_subquery_hits(
        self,
        subquestion_list: list[str],
        *,
        chunk_k: int | None = None,
    ) -> tuple[list[dict[str, float]], dict[str, float], dict[str, dict[str, RetrievedChunk]]]:
        effective_k = self._effective_chunk_k(chunk_k)
        document_rank_list: list[dict[str, float]] = []
        best_distance: dict[str, float] = {}
        chunks_by_applicant: dict[str, dict[str, RetrievedChunk]] = {}

        if effective_k == 0 or not self._pool_records:
            return document_rank_list, best_distance, chunks_by_applicant

        for subquery in subquestion_list:
            raw_hits = self.vectorstore.similarity_search_with_score(subquery, k=effective_k)
            ordered_hits = sorted(raw_hits, key=lambda pair: float(pair[1]))

            rank_dict: dict[str, float] = {}
            for doc, raw_score in ordered_hits:
                app_id = str(doc.metadata.get("ID", "")).strip()
                if not app_id or app_id not in self._pool_records:
                    continue

                distance = float(raw_score)
                # Keep the first/lowest cosine distance per (subquery, applicant_id) without overwriting.
                if app_id not in rank_dict:
                    rank_dict[app_id] = distance

                if app_id not in best_distance or distance < best_distance[app_id]:
                    best_distance[app_id] = distance

                chunk_text = doc.page_content
                chunk_key = chunk_text.strip()
                app_chunks = chunks_by_applicant.setdefault(app_id, {})
                existing = app_chunks.get(chunk_key)
                if existing is None or distance < existing.distance_score:
                    app_chunks[chunk_key] = RetrievedChunk(
                        chunk_text=chunk_text,
                        distance_score=distance,
                        similarity_score=self.cosine_distance_to_similarity(distance),
                        subquery=subquery,
                    )

            document_rank_list.append(rank_dict)

        return document_rank_list, best_distance, chunks_by_applicant

    def retrieve_id_and_rerank(
        self,
        subquestion_list: list[str],
        *,
        chunk_k: int | None = None,
    ) -> dict[str, float]:
        """Run non-overwriting chunk search per sub-query and merge via RRF (`k=50`)."""
        document_rank_list, _, _ = self._collect_subquery_hits(subquestion_list, chunk_k=chunk_k)
        return self.__reciprocal_rank_fusion__(document_rank_list, k=50)

    def retrieve_documents_with_id(
        self,
        doc_id_with_score: dict[str, float],
        threshold: int | None = None,
    ) -> list[str]:
        """Return Small-to-Big resume strings ordered by RRF score (untruncated when `threshold=None`)."""
        ranked_ids = [
            str(app_id).strip()
            for app_id in sorted(doc_id_with_score, key=doc_id_with_score.get, reverse=True)
        ]
        if threshold is not None:
            ranked_ids = ranked_ids[:threshold]
        return [
            f"Applicant ID {app_id}\n{self._pool_records[app_id]['full_resume_text']}"
            for app_id in ranked_ids
            if app_id in self._pool_records
        ]

    def retrieve_evidence(
        self,
        queries: list[str],
        *,
        rag_mode: RAGMode = "RAG Fusion",
        top_k_candidates: int | None = None,
        chunks_per_candidate: int = 3,
        chunk_k: int | None = None,
    ) -> RetrievalBatchResult:
        """Retrieve ranked Small-to-Big `CandidateEvidenceBundle` records across the applicant pool."""
        total_pool_size = len(self._pool_order)
        if total_pool_size == 0:
            return RetrievalBatchResult(
                rag_mode=rag_mode,
                queries_used=queries,
                total_pool_size=0,
                candidates=[],
            )

        document_rank_list, best_distance, chunks_by_applicant = self._collect_subquery_hits(
            queries,
            chunk_k=chunk_k,
        )
        rrf_scores: dict[str, float] = self.__reciprocal_rank_fusion__(document_rank_list, k=50)

        matched_ids = [app_id for app_id in self._pool_order if rrf_scores.get(app_id, 0.0) > 0.0]
        unmatched_ids = [app_id for app_id in self._pool_order if rrf_scores.get(app_id, 0.0) <= 0.0]

        matched_ids.sort(key=lambda app_id: (-float(rrf_scores[app_id]), best_distance[app_id], app_id))
        unmatched_ids.sort()
        ordered_ids = matched_ids + unmatched_ids

        if top_k_candidates is not None:
            ordered_ids = ordered_ids[: max(0, int(top_k_candidates))]

        max_chunks = max(0, int(chunks_per_candidate))
        bundles: list[CandidateEvidenceBundle] = []
        for rank_idx, app_id in enumerate(ordered_ids, start=1):
            meta = self._pool_records[app_id]
            deduped_chunks = sorted(
                chunks_by_applicant.get(app_id, {}).values(),
                key=lambda chunk: (chunk.distance_score, chunk.subquery),
            )[:max_chunks]

            bundles.append(
                CandidateEvidenceBundle(
                    external_applicant_id=app_id,
                    application_id=meta["application_id"],
                    full_name=meta["full_name"],
                    email=meta["email"],
                    applied_role=meta["applied_role"],
                    full_resume_text=meta["full_resume_text"],
                    rrf_score=float(rrf_scores.get(app_id, 0.0)),
                    best_distance_score=best_distance.get(app_id),
                    rank=rank_idx,
                    matched_chunks=deduped_chunks,
                )
            )

        return RetrievalBatchResult(
            rag_mode=rag_mode,
            queries_used=queries,
            total_pool_size=total_pool_size,
            candidates=bundles,
        )


def retrieve_candidate_evidence(
    vectorstore: FAISS,
    applications_df: pd.DataFrame,
    rubric_or_query: JDRubric | str,
    *,
    rag_mode: RAGMode = "RAG Fusion",
    top_k_candidates: int | None = None,
    chunks_per_candidate: int = 3,
    api_key: str | None = None,
    model: str | None = None,
    llm: Any | None = None,
) -> RetrievalBatchResult:
    """Execute pool-wide Generic RAG or RAG Fusion retrieval returning `RetrievalBatchResult`."""
    if rag_mode not in ("Generic RAG", "RAG Fusion"):
        raise ValueError(f"Unsupported rag_mode '{rag_mode}'. Expected 'Generic RAG' or 'RAG Fusion'.")

    base_query = rubric_to_search_query(rubric_or_query)
    queries_used: list[str] = [base_query]
    seen_queries = {base_query.lower()}

    if rag_mode == "RAG Fusion":
        subquestions = _generate_fusion_subquestions(
            base_query,
            api_key=api_key,
            model=model,
            llm=llm,
        )
        for subq in subquestions:
            key = subq.lower()
            if key not in seen_queries:
                seen_queries.add(key)
                queries_used.append(subq)

    retriever = AutoHireRAGRetriever(vectorstore, applications_df)
    return retriever.retrieve_evidence(
        queries_used,
        rag_mode=rag_mode,
        top_k_candidates=top_k_candidates,
        chunks_per_candidate=chunks_per_candidate,
    )
