
"""
index_documents.py
Index research PDFs into the persistent ChromaDB database.
"""

import time

from ingestion import ingest_documents
from chunking import chunk_documents
from embeddings import embed_chunks
from vector_store import VectorStore


def index_documents():
    start_time = time.perf_counter()

    print("\n=== OncoExplain: Document Indexing ===")

    # Step 1: Ingest PDFs
    print("\n[1/4] Reading PDF documents...")
    ingested = ingest_documents()

    documents = ingested["documents"]
    print(f"Documents processed: {len(documents)}")

    # Step 2: Create chunks
    print("\n[2/4] Splitting documents into chunks...")
    chunks = chunk_documents(documents)

    print(f"Chunks generated: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks were generated. Indexing stopped.")

    # Step 3: Generate embeddings
    print("\n[3/4] Generating embeddings...")
    embedded_chunks = embed_chunks(chunks)

    print(f"Embeddings generated: {len(embedded_chunks)}")

    # Step 4: Store embeddings
    print("\n[4/4] Storing embeddings in ChromaDB...")
    store = VectorStore()

    before_count = store.get_stats()["total_chunks"]

    stored_count = store.add_chunks(embedded_chunks)

    stats = store.get_stats()

    print("\n=== Indexing Summary ===")
    print(f"Chunks processed       : {stored_count}")
    print(f"Previous database size : {before_count}")
    print(f"Current database size  : {stats['total_chunks']}")
    print(f"Database location      : {stats['storage_path']}")
    print(f"Total time             : {time.perf_counter() - start_time:.2f}s")

    if stats["total_chunks"] < len(embedded_chunks):
        raise RuntimeError("Database count is lower than expected.")

    print("\nDocument indexing completed successfully!")


if __name__ == "__main__":
    index_documents()
