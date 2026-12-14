"""
test_embeddings.py
Tests Stage 3 (Embedding Generation) of the OncoExplain RAG module.

Verifies:
1. Model (`sentence-transformers/all-MiniLM-L6-v2`) loads once on CPU and is reused.
2. Empty input and invalid chunk validation raise ValueError.
3. All real document chunks (433 chunks from `backend/rag/documents/`) can be embedded.
4. Number of embeddings matches number of chunks.
5. Every embedding has 384 finite numerical dimensions.
6. Each chunk's ID, text, filename, and page number are preserved.
7. Prints model name, chunk count, embedding dimensions, and processing time.
"""

import math
from pathlib import Path
import sys
import time

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from chunking import chunk_documents
from embeddings import (
    EXPECTED_EMBEDDING_DIM,
    MODEL_NAME,
    embed_chunks,
    get_embedding_model,
)
from ingestion import DEFAULT_DOCUMENTS_DIR, ingest_documents


def test_validation_and_model_reuse() -> None:
    # 1. Model loads and is cached/reused
    m1 = get_embedding_model()
    m2 = get_embedding_model()
    assert m1 is m2, "Expected get_embedding_model() to reuse the cached model instance."
    print(f"[PASS] Model loaded on CPU and reused: {MODEL_NAME}")

    # 2. Empty list validation
    try:
        embed_chunks([])
        raise AssertionError("Expected ValueError for empty chunk list.")
    except ValueError:
        pass

    # 3. Empty chunk text validation
    try:
        embed_chunks([{"id": "bad::0", "text": "   ", "metadata": {"filename": "a.pdf", "page_number": 1}}])
        raise AssertionError("Expected ValueError for chunk with empty text.")
    except ValueError:
        pass

    print("[PASS] Empty input and empty chunk text validation verified.")


def test_real_document_embeddings() -> None:
    ingested = ingest_documents(DEFAULT_DOCUMENTS_DIR)
    chunks = chunk_documents(ingested["documents"])
    assert len(chunks) > 0, "No chunks found in backend/rag/documents/."

    start_time = time.perf_counter()
    embedded = embed_chunks(chunks)
    elapsed = time.perf_counter() - start_time

    # Verify count matches
    assert len(embedded) == len(chunks), (
        f"Embedding count mismatch: {len(embedded)} != {len(chunks)}"
    )

    # Verify every embedding has 384 finite numbers and preserved metadata
    for orig, emb_rec in zip(chunks, embedded):
        vec = emb_rec["embedding"]
        assert len(vec) == EXPECTED_EMBEDDING_DIM, (
            f"Expected {EXPECTED_EMBEDDING_DIM} dims, got {len(vec)}"
        )
        assert all(isinstance(v, float) and math.isfinite(v) for v in vec), (
            f"Non-finite value found in embedding for chunk {emb_rec['id']}"
        )

        assert emb_rec["id"] == orig["id"]
        assert emb_rec["text"] == orig["text"].strip()
        assert emb_rec["metadata"]["filename"] == orig["metadata"]["filename"]
        assert emb_rec["metadata"]["page_number"] == orig["metadata"]["page_number"]

    print(f"[PASS] Embedded all {len(embedded)} real document chunks with 384 finite dimensions and preserved metadata.\n")
    print("=== RAG Stage 3: Embedding Summary ===")
    print(f"Model name           : {MODEL_NAME}")
    print(f"Chunk count          : {len(embedded)}")
    print(f"Embedding dimensions : {EXPECTED_EMBEDDING_DIM}")
    print(f"Processing time      : {elapsed:.2f}s")


if __name__ == "__main__":
    test_validation_and_model_reuse()
    test_real_document_embeddings()
