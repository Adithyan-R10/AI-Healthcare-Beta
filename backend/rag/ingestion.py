"""
ingestion.py
Stage 1 of the OncoExplain RAG module: PDF Document Ingestion.

Reads all PDF files from `backend/rag/documents/` using PyMuPDF (fitz),
extracts text page by page, skips empty pages, handles unreadable PDFs
gracefully, and stores each page's text alongside its filename and page number.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pymupdf


DEFAULT_DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"


def extract_pdf_pages(pdf_path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]:
    """
    Extract non-empty text pages from a single PDF file.

    Returns:
        A list of page dicts (`{"text": ..., "metadata": {"filename": ..., "page_number": ...}}`),
        or None if the PDF could not be opened or read.
    """
    path = Path(pdf_path)
    pages: List[Dict[str, Any]] = []

    try:
        with pymupdf.open(path) as doc:
            for page_number, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                cleaned_text = raw_text.strip()

                # Skip empty or whitespace-only pages
                if not cleaned_text:
                    continue

                pages.append({
                    "text": cleaned_text,
                    "metadata": {
                        "filename": path.name,
                        "page_number": page_number,
                    },
                })
    except Exception as exc:
        print(f"[WARNING] Could not read PDF '{path.name}': {exc}")
        return None

    return pages


def ingest_documents(
    documents_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Read all PDF files inside `documents_dir` and extract text page by page.

    Args:
        documents_dir: Folder containing PDF files. Defaults to `backend/rag/documents/`.

    Returns:
        Dictionary containing extracted page records and summary counts:
        `documents`, `num_pdfs`, `num_readable_pdfs`, `num_failed_pdfs`,
        `num_pages`, and `num_characters`.
    """
    target_dir = Path(documents_dir) if documents_dir is not None else DEFAULT_DOCUMENTS_DIR

    if not target_dir.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Created missing documents directory: {target_dir}")

    pdf_files = sorted(
        p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )

    all_pages: List[Dict[str, Any]] = []
    readable_pdfs = 0
    failed_pdfs = 0

    for pdf_path in pdf_files:
        extracted = extract_pdf_pages(pdf_path)
        if extracted is None:
            failed_pdfs += 1
            continue

        readable_pdfs += 1
        all_pages.extend(extracted)

    total_characters = sum(len(item["text"]) for item in all_pages)

    return {
        "documents": all_pages,
        "num_pdfs": len(pdf_files),
        "num_readable_pdfs": readable_pdfs,
        "num_failed_pdfs": failed_pdfs,
        "num_pages": len(all_pages),
        "num_characters": total_characters,
    }


if __name__ == "__main__":
    summary = ingest_documents()
    print("=== RAG Stage 1: PDF Ingestion Summary ===")
    print(f"Documents folder     : {DEFAULT_DOCUMENTS_DIR}")
    print(f"PDF files found      : {summary['num_pdfs']}")
    print(f"Readable PDFs        : {summary['num_readable_pdfs']}")
    print(f"Unreadable PDFs      : {summary['num_failed_pdfs']}")
    print(f"Non-empty pages      : {summary['num_pages']}")
    print(f"Extracted characters : {summary['num_characters']}")
