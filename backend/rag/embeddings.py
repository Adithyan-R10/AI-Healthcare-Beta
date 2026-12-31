"""
embeddings.py
Stage 3 of the OncoExplain RAG module: Embedding Generation.

Uses `sentence-transformers/all-MiniLM-L6-v2` on CPU to generate 384-dimensional
embeddings for chunks produced by `chunking.py`. Loads the model once and reuses
the cached instance across calls, while preserving each chunk's ID, text,
filename, and page number metadata.
"""

import time
from typing import Any, Dict, List

from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_EMBEDDING_DIM = 384

_MODEL_CACHE: Dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """
    Load the SentenceTransformer model once on CPU and reuse it on subsequent calls.
    """
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def _validate_vectors(vectors: np.ndarray, expected_count: int) -> None:
    """Validate embedding array shape, dimension (384), and numerical finiteness."""
    if vectors.ndim != 2 or vectors.shape[0] != expected_count:
        raise ValueError(
            f"Expected embedding shape ({expected_count}, {EXPECTED_EMBEDDING_DIM}), "
            f"got {vectors.shape}."
        )
    if vectors.shape[1] != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EXPECTED_EMBEDDING_DIM}-dimensional embeddings, "
            f"got {vectors.shape[1]}."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Generated embeddings contain non-finite (NaN or Inf) values.")


def embed_chunks(
    chunks: List[Dict[str, Any]],
    model_name: str = MODEL_NAME,
    batch_size: int = 32,
    normalize_embeddings: bool = True,
) -> List[Dict[str, Any]]:
    """
    Generate one 384-dimensional embedding per chunk from `chunking.py`.

    Preserves each chunk's `id`, `text`, `filename`, and `page_number` metadata.
    """
    if not chunks:
        raise ValueError("Cannot generate embeddings for an empty chunk list.")

    texts: List[str] = []
    for idx, chunk in enumerate(chunks):
        if "id" not in chunk or not str(chunk["id"]).strip():
            raise ValueError(f"Chunk at index {idx} is missing a valid 'id'.")
        text = (chunk.get("text") or "").strip()
        if not text:
            raise ValueError(f"Chunk '{chunk['id']}' has empty text.")
        texts.append(text)

    model = get_embedding_model(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    _validate_vectors(vectors, expected_count=len(chunks))

    embedded_chunks: List[Dict[str, Any]] = []
    for i, chunk in enumerate(chunks):
        meta = chunk.get("metadata", {})
        preserved_meta: Dict[str, Any] = {
            "filename": str(meta.get("filename", "unknown.pdf")),
            "page_number": int(meta.get("page_number", 1)),
        }
        if "chunk_index" in meta:
            preserved_meta["chunk_index"] = int(meta["chunk_index"])

        embedded_chunks.append({
            "id": str(chunk["id"]),
            "text": texts[i],
            "embedding": vectors[i].tolist(),
            "metadata": preserved_meta,
        })

    return embedded_chunks


@lru_cache(maxsize=128)
def _cached_embed_query(
    cleaned_query: str,
    model_name: str,
    normalize_embeddings: bool
) -> tuple:

    model = get_embedding_model(model_name)

    vector = model.encode(
        [cleaned_query],
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    )

    vector = np.asarray(vector, dtype=np.float32)
    _validate_vectors(vector, expected_count=1)

    return tuple(vector[0].tolist())


def embed_query(
    query: str,
    model_name: str = MODEL_NAME,
    normalize_embeddings: bool = True,
) -> List[float]:

    cleaned_query = (query or "").strip()

    if not cleaned_query:
        raise ValueError(
            "Cannot generate an embedding for an empty query string."
        )

    return list(
        _cached_embed_query(
            cleaned_query,
            model_name,
            normalize_embeddings
        )
    )


if __name__ == "__main__":
    try:
        from .chunking import chunk_documents
        from .ingestion import ingest_documents
    except ImportError:
        from chunking import chunk_documents
        from ingestion import ingest_documents

    ingested = ingest_documents()
    chunks = chunk_documents(ingested["documents"])
    start_time = time.perf_counter()
    embedded = embed_chunks(chunks)
    elapsed = time.perf_counter() - start_time

    print("=== RAG Stage 3: Embedding Generation Summary ===")
    print(f"Model name           : {MODEL_NAME}")
    print(f"Chunk count          : {len(embedded)}")
    print(f"Embedding dimensions : {len(embedded[0]['embedding']) if embedded else 0}")
    print(f"Processing time      : {elapsed:.2f}s")
