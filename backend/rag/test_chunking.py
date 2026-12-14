"""
test_chunking.py
Tests Stage 2 (Text Chunking) of the OncoExplain RAG module.

Verifies:
1. Chunk creation (~800 chars) on multi-page PDFs ingested via `ingestion.py`
2. 150-character overlap between consecutive chunks
3. Metadata preservation (`filename`, `page_number`, `chunk_index`) and unique chunk IDs
4. Short text and empty/whitespace-only text handling
5. End-to-end summary output (documents, pages, chunks, average chunk length)
"""

from pathlib import Path
import sys
import tempfile

import pymupdf

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_documents,
    print_chunk_summary,
    split_text_into_chunks,
    summarize_chunks,
)
from ingestion import DEFAULT_DOCUMENTS_DIR, ingest_documents


def find_overlap_length(prev_chunk: str, next_chunk: str) -> int:
    """Return length of the longest suffix of `prev_chunk` that matches a prefix of `next_chunk`."""
    max_possible = min(len(prev_chunk), len(next_chunk))
    for k in range(max_possible, 0, -1):
        if prev_chunk.endswith(next_chunk[:k]):
            return k
    return 0


def test_short_and_empty_text() -> None:
    short_text = "  Benign fibroadenoma shows uniform glandular architecture.  "
    short_chunks = split_text_into_chunks(short_text)
    assert len(short_chunks) == 1, f"Expected 1 chunk for short text, got {len(short_chunks)}"
    assert short_chunks[0] == short_text.strip()

    empty_chunks = split_text_into_chunks("   \n\t   ")
    assert empty_chunks == [], f"Expected 0 chunks for whitespace text, got {empty_chunks}"
    print("[PASS] Short text & empty text handling verified.")


def test_overlap_and_chunk_size() -> None:
    long_text = " ".join(
        f"[S{i:02d}] Breast histopathology evaluation examines nuclear pleomorphism, "
        f"mitotic count, and tubule formation at magnification level {i}."
        for i in range(1, 22)
    )  # ~2900 characters with unique sentences

    chunks = split_text_into_chunks(
        long_text,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )
    assert len(chunks) >= 3, f"Expected >= 3 chunks for ~2900 chars, got {len(chunks)}"

    for i, c in enumerate(chunks):
        assert len(c) > 0, f"Chunk {i} is empty!"
        assert len(c) <= DEFAULT_CHUNK_SIZE, f"Chunk {i} exceeds chunk_size ({len(c)})"

    for i in range(len(chunks) - 1):
        overlap_len = find_overlap_length(chunks[i], chunks[i + 1])
        assert 140 <= overlap_len <= DEFAULT_CHUNK_OVERLAP, (
            f"Expected ~150-char overlap between chunk {i} and {i + 1}, got {overlap_len}"
        )

    print(
        f"[PASS] Chunk creation & overlap verified "
        f"({len(chunks)} chunks from {len(long_text)} chars, overlap ~150 chars)."
    )


def test_ingestion_to_chunking_pipeline() -> None:
    sentence_long = (
        "EfficientNetV2-ViT combines convolutional feature extraction with Vision Transformer self-attention "
        "to classify breast biopsy patches as benign or malignant using color-preserving LAB CLAHE preprocessing. "
    )
    long_page_text = (sentence_long * 10).strip()  # ~2000+ chars
    short_page_text = "Short clinical note: Grad-CAM highlights discriminative tissue regions."

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)

        # PDF 1: Two non-empty pages (one long, one short)
        doc1 = pymupdf.open()
        p1 = doc1.new_page()
        p1.insert_textbox(pymupdf.Rect(50, 50, 545, 750), long_page_text)
        p2 = doc1.new_page()
        p2.insert_textbox(pymupdf.Rect(50, 50, 545, 750), short_page_text)
        doc1.save(tmp_path / "pathology_notes.pdf")
        doc1.close()

        # PDF 2: One short page
        doc2 = pymupdf.open()
        p3 = doc2.new_page()
        p3.insert_textbox(pymupdf.Rect(50, 50, 545, 750), "Tabular ANN uses 30 WDBC measurements with SHAP and LIME.")
        doc2.save(tmp_path / "tabular_xai.pdf")
        doc2.close()

        ingested = ingest_documents(tmp_path)
        pages = ingested["documents"]
        chunks = chunk_documents(pages)

        # Verify unique IDs, non-empty text, and preserved metadata
        chunk_ids = [c["id"] for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk IDs found!"
        assert len(chunks) > len(pages), "Expected long page to split into multiple chunks."

        for c in chunks:
            assert len(c["text"].strip()) > 0
            assert c["metadata"]["filename"] in {"pathology_notes.pdf", "tabular_xai.pdf"}
            assert isinstance(c["metadata"]["page_number"], int) and c["metadata"]["page_number"] >= 1
            assert isinstance(c["metadata"]["chunk_index"], int) and c["metadata"]["chunk_index"] >= 0

        summary = summarize_chunks(pages, chunks)
        assert summary["total_documents"] == 2
        assert summary["total_pages"] == 3
        assert summary["total_chunks"] == len(chunks)

        print("[PASS] Ingestion -> Chunking pipeline & metadata preservation verified.\n")
        print_chunk_summary(summary, title="Sample PDFs Chunking Summary")

    # Also summarize real documents in backend/rag/documents/ if any are present
    real_ingested = ingest_documents(DEFAULT_DOCUMENTS_DIR)
    real_pages = real_ingested["documents"]
    real_chunks = chunk_documents(real_pages)
    real_summary = summarize_chunks(real_pages, real_chunks)
    print()
    print_chunk_summary(real_summary, title=f"Real Documents Folder Summary ({DEFAULT_DOCUMENTS_DIR.name}/)")


def run_all_tests() -> None:
    test_short_and_empty_text()
    test_overlap_and_chunk_size()
    test_ingestion_to_chunking_pipeline()


if __name__ == "__main__":
    run_all_tests()
