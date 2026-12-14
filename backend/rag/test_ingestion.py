"""
test_ingestion.py
Simple beginner-friendly test for Stage 1 RAG PDF ingestion (`backend/rag/ingestion.py`).

Tests:
1. Ingesting sample PDFs (including skipping blank pages and handling unreadable PDFs).
2. Ingesting all real PDFs placed inside `backend/rag/documents/`.
"""

from pathlib import Path
import sys
import tempfile

import pymupdf

# Allow running directly from project root or from `backend/rag/`
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from ingestion import DEFAULT_DOCUMENTS_DIR, ingest_documents


def create_sample_pdfs(folder: Path) -> None:
    """Create sample PDFs in `folder` to verify text extraction, blank-page skip, and error handling."""
    # 1. Valid 3-page PDF where page 2 is blank
    pdf_one = pymupdf.open()
    page1 = pdf_one.new_page()
    page1.insert_text((72, 72), "OncoExplain RAG Stage 1: Breast histopathology overview.")
    pdf_one.new_page()  # Blank page (should be skipped)
    page3 = pdf_one.new_page()
    page3.insert_text((72, 72), "Grad-CAM highlights influential regions in biopsy images.")
    pdf_one.save(folder / "sample_guide.pdf")
    pdf_one.close()

    # 2. Valid 1-page PDF
    pdf_two = pymupdf.open()
    p = pdf_two.new_page()
    p.insert_text((72, 72), "SHAP and LIME explain tabular WDBC feature predictions.")
    pdf_two.save(folder / "sample_xai.pdf")
    pdf_two.close()

    # 3. Unreadable / corrupted PDF (should be handled gracefully)
    (folder / "corrupt_file.pdf").write_bytes(b"This is not a valid PDF file.")


def run_test() -> None:
    print("=== Test 1: Sample PDFs (with empty page & unreadable PDF) ===")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        create_sample_pdfs(tmp_path)

        result = ingest_documents(tmp_path)

        print(f"PDFs found           : {result['num_pdfs']}")
        print(f"Readable PDFs        : {result['num_readable_pdfs']}")
        print(f"Unreadable PDFs      : {result['num_failed_pdfs']}")
        print(f"Pages extracted      : {result['num_pages']}")
        print(f"Extracted characters : {result['num_characters']}")

        assert result["num_pdfs"] == 3, f"Expected 3 PDFs, got {result['num_pdfs']}"
        assert result["num_readable_pdfs"] == 2
        assert result["num_failed_pdfs"] == 1
        assert result["num_pages"] == 3, f"Expected 3 non-empty pages, got {result['num_pages']}"
        assert result["num_characters"] > 0

        for item in result["documents"]:
            assert "text" in item and len(item["text"]) > 0
            assert "filename" in item["metadata"]
            assert "page_number" in item["metadata"]

        print("[PASS] Sample ingestion test passed (blank page skipped, corrupt PDF handled gracefully).\n")

    print(f"=== Test 2: Real Documents Folder ({DEFAULT_DOCUMENTS_DIR}) ===")
    real_result = ingest_documents(DEFAULT_DOCUMENTS_DIR)
    print(f"PDFs found           : {real_result['num_pdfs']}")
    print(f"Pages extracted      : {real_result['num_pages']}")
    print(f"Extracted characters : {real_result['num_characters']}")

    if real_result["num_pdfs"] == 0:
        print("[INFO] No PDFs in backend/rag/documents/ yet. Add PDF files there and re-run to inspect them.")


if __name__ == "__main__":
    run_test()
