"""
chunking.py
Stage 2 of the OncoExplain RAG module: Text Chunking.

Splits page-level documents from `ingestion.py` into overlapping text chunks
(~800 characters with 150-character overlap), preserves document metadata
(`document_id`, `filename`, `page_number`, `chunk_index`), and assigns a unique ID to every chunk
so the output can be passed directly to embedding and vector store stages.
"""

from typing import Any, Dict, List, Optional


DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """
    Split a single string into non-empty overlapping chunks.

    Prefers splitting on whitespace boundaries near `chunk_size` so words are not
    cut awkwardly, while maintaining approximately `chunk_overlap` characters
    between consecutive chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    text_len = len(cleaned)
    start = 0

    while start < text_len:
        raw_end = min(start + chunk_size, text_len)
        end = raw_end

        # If not at the end of the text, try snapping back to whitespace near raw_end
        if raw_end < text_len:
            min_break = start + (chunk_size // 2)
            space_idx = cleaned.rfind(" ", min_break, raw_end + 1)
            newline_idx = cleaned.rfind("\n", min_break, raw_end + 1)
            break_idx = max(space_idx, newline_idx)
            if break_idx > start:
                end = break_idx

        chunk_text = cleaned[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)

        if end >= text_len:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def chunk_documents(
    pages: List[Dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Convert page-level records from `ingestion.py` into chunk records.

    Each returned chunk has the structure:
        {
            "id": "<filename>::p<page_number>::c<chunk_index>",
            "text": "...",
            "metadata": {
                "document_id": "...",
                "filename": "...",
                "page_number": 1,
                "chunk_index": 0,
            },
        }
    """
    all_chunks: List[Dict[str, Any]] = []
    seen_ids = set()

    for page_record in pages:
        raw_text = page_record.get("text", "")
        meta = page_record.get("metadata", {})
        filename = str(meta.get("filename", "unknown.pdf"))
        document_id = str(meta.get("document_id", filename))
        page_number = int(meta.get("page_number", 1))

        text_chunks = split_text_into_chunks(
            raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_index, chunk_text in enumerate(text_chunks):
            base_id = f"{filename}::p{page_number}::c{chunk_index}"
            chunk_id = base_id
            suffix = 1
            while chunk_id in seen_ids:
                chunk_id = f"{base_id}::{suffix}"
                suffix += 1
            seen_ids.add(chunk_id)

            all_chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "document_id": document_id,
                    "filename": filename,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                },
            })

    return all_chunks


def summarize_chunks(
    pages: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute summary statistics across ingested pages and generated chunks."""
    unique_docs = {
        str(p.get("metadata", {}).get("filename", "unknown.pdf"))
        for p in pages
    }
    total_chunks = len(chunks)
    avg_len = (
        sum(len(c["text"]) for c in chunks) / total_chunks
        if total_chunks > 0
        else 0.0
    )

    return {
        "total_documents": len(unique_docs),
        "total_pages": len(pages),
        "total_chunks": total_chunks,
        "average_chunk_length": round(avg_len, 2),
    }


def print_chunk_summary(summary: Dict[str, Any], title: str = "RAG Stage 2: Text Chunking Summary") -> None:
    """Print a formatted chunking summary."""
    print(f"=== {title} ===")
    print(f"Total documents      : {summary['total_documents']}")
    print(f"Total pages          : {summary['total_pages']}")
    print(f"Total chunks         : {summary['total_chunks']}")
    print(f"Average chunk length : {summary['average_chunk_length']} characters")


if __name__ == "__main__":
    try:
        from .ingestion import ingest_documents
    except ImportError:
        from ingestion import ingest_documents

    ingested = ingest_documents()
    pages = ingested["documents"]
    chunks = chunk_documents(pages)
    summary = summarize_chunks(pages, chunks)
    print_chunk_summary(summary)
