"""RAG indexing and retrieval adapters wrapping existing `demo/` implementations."""

from autohire.rag.indexer import build_faiss_index, get_embedding_model, load_faiss_index
from autohire.rag.retriever_adapter import (
    AutoHireRAGRetriever,
    parse_subquestions,
    retrieve_candidate_evidence,
    rubric_to_search_query,
)

__all__ = [
    "AutoHireRAGRetriever",
    "build_faiss_index",
    "get_embedding_model",
    "load_faiss_index",
    "parse_subquestions",
    "retrieve_candidate_evidence",
    "rubric_to_search_query",
]
