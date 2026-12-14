
"""
test_vector_store.py
Tests for Stage 4: ChromaDB vector storage.
Uses a temporary database to protect the real research database.
"""

import gc
import tempfile

from pathlib import Path

from vector_store import VectorStore, EXPECTED_EMBEDDING_DIM

def make_embedding(index):
    """Create a simple test vector with 384 dimensions."""
    vector = [0.0] * EXPECTED_EMBEDDING_DIM
    vector[index] = 1.0
    return vector

def make_chunk(chunk_id, text, filename, page, vector_index):
    return {
        "id": chunk_id,
        "text": text,
        "embedding": make_embedding(vector_index),
        "metadata": {
            "filename": filename,
            "page_number": page,
            "chunk_index": 0
        }
    }

def run_tests():
    with tempfile.TemporaryDirectory() as temp_dir:
        print("\n=== ChromaDB Vector Store Tests ===")

        # Test 1: Initialize database
        store = VectorStore(persist_directory=temp_dir)
        assert store.get_stats()["total_chunks"] == 0
        print("PASS: Database initialization")

        # Test 2: Insert chunks
        chunks = [
            make_chunk(
                "chunk_1",
                "Breast cancer histopathology research.",
                "paper1.pdf",
                1,
                0
            ),
            make_chunk(
                "chunk_2",
                "Explainable AI methods in healthcare.",
                "paper2.pdf",
                5,
                1
            )
        ]

        inserted = store.add_chunks(chunks)

        assert inserted == 2
        assert store.get_stats()["total_chunks"] == 2
        print("PASS: Chunk insertion")

        # Test 3: Similarity search
        results = store.search(
            query_embedding=make_embedding(0),
            n_results=2
        )

        assert len(results) == 2
        assert results[0]["id"] == "chunk_1"
        assert "histopathology" in results[0]["text"]
        assert results[0]["metadata"]["filename"] == "paper1.pdf"
        assert results[0]["metadata"]["page_number"] == 1
        print("PASS: Similarity search and metadata retrieval")

        # Test 4: Upsert should update, not duplicate
        updated_chunk = make_chunk(
            "chunk_1",
            "Updated breast cancer research content.",
            "paper1.pdf",
            2,
            0
        )

        store.add_chunks([updated_chunk])

        assert store.get_stats()["total_chunks"] == 2

        updated_results = store.search(
            query_embedding=make_embedding(0),
            n_results=1
        )

        assert updated_results[0]["text"] == (
            "Updated breast cancer research content."
        )
        print("PASS: Duplicate-safe upsert")

        # Test 5: Persistence after reopening
        del store
        gc.collect()

        reopened_store = VectorStore(persist_directory=temp_dir)

        assert reopened_store.get_stats()["total_chunks"] == 2

        persisted_results = reopened_store.search(
            query_embedding=make_embedding(0),
            n_results=1
        )

        assert persisted_results[0]["id"] == "chunk_1"
        print("PASS: Data persistence after reopening")

        # Test 6: Empty input validation
        try:
            reopened_store.add_chunks([])
            raise AssertionError("Empty input should have failed.")
        except ValueError:
            print("PASS: Empty input validation")

        # Close ChromaDB before the temporary directory is deleted.
        client = reopened_store.client

        reopened_store.collection = None
        reopened_store.client = None

        del reopened_store

        client._system.stop()

        del client
        gc.collect()

        print("\nAll Stage 4 tests passed!")

if __name__ == "__main__":
    run_tests()