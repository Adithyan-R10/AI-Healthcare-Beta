"""RAG (Retrieval-Augmented Generation) module for OncoExplain."""

from .chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_documents,
    print_chunk_summary,
    split_text_into_chunks,
    summarize_chunks,
)
from .embeddings import (
    EXPECTED_EMBEDDING_DIM,
    MODEL_NAME,
    embed_chunks,
    embed_query,
    get_embedding_model,
)
from .ingestion import extract_pdf_pages, ingest_documents

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "MODEL_NAME",
    "EXPECTED_EMBEDDING_DIM",
    "extract_pdf_pages",
    "ingest_documents",
    "split_text_into_chunks",
    "chunk_documents",
    "summarize_chunks",
    "print_chunk_summary",
    "get_embedding_model",
    "embed_chunks",
    "embed_query",
]
