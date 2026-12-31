
"""
vector_store.py
Stage 4: Persistent vector storage using ChromaDB.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb


# Store the database relative to this file.
VECTOR_STORE_PATH = Path(__file__).resolve().parent / "vectorstore"
COLLECTION_NAME = "oncoexplain_research"
EXPECTED_EMBEDDING_DIM = 384


class VectorStore:
    """Manage persistent storage and similarity search with ChromaDB."""

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        persist_directory=None
    ):
        self.vector_store_path = Path(
            persist_directory or VECTOR_STORE_PATH
        )

        self.vector_store_path.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.vector_store_path)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _validate_chunks(chunks: List[Dict[str, Any]]) -> None:
        if not chunks:
            raise ValueError("Cannot store an empty chunk list.")

        seen_ids = set()

        for index, chunk in enumerate(chunks):
            if not chunk.get("id"):
                raise ValueError(
                    f"Chunk at index {index} has no ID."
                )

            chunk_id = str(chunk["id"])

            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID: {chunk_id}"
                )

            seen_ids.add(chunk_id)

            if not chunk.get("text", "").strip():
                raise ValueError(
                    f"Chunk {chunk_id} has empty text."
                )

            embedding = chunk.get("embedding")

            if not isinstance(embedding, list):
                raise ValueError(
                    f"Chunk {chunk_id} has invalid embedding."
                )

            if len(embedding) != EXPECTED_EMBEDDING_DIM:
                raise ValueError(
                    f"Chunk {chunk_id} must have "
                    f"{EXPECTED_EMBEDDING_DIM} dimensions."
                )

            if not all(
                isinstance(value, (int, float))
                and float("-inf") < float(value) < float("inf")
                for value in embedding
            ):
                raise ValueError(
                    f"Chunk {chunk_id} has invalid vector values."
                )

            metadata = chunk.get("metadata", {})

            for key, value in metadata.items():
                if not isinstance(
                    value, (str, int, float, bool)
                ):
                    raise ValueError(
                        f"Metadata field '{key}' in {chunk_id} "
                        "must contain a string, number, or boolean."
                    )

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """Insert or update embedded chunks."""

        self._validate_chunks(chunks)

        self.collection.upsert(
            ids=[str(chunk["id"]) for chunk in chunks],
            documents=[chunk["text"] for chunk in chunks],
            embeddings=[chunk["embedding"] for chunk in chunks],
            metadatas=[
                chunk.get("metadata", {})
                for chunk in chunks
            ]
        )

        return len(chunks)

    def search(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Find similar chunks.

        If 'where' is supplied, search only documents matching
        the specified metadata filter.
        """

        if not query_embedding:
            raise ValueError(
                "Query embedding cannot be empty."
            )

        if len(query_embedding) != EXPECTED_EMBEDDING_DIM:
            raise ValueError(
                f"Query embedding must have "
                f"{EXPECTED_EMBEDDING_DIM} dimensions."
            )

        if not all(
            isinstance(value, (int, float))
            and float("-inf") < float(value) < float("inf")
            for value in query_embedding
        ):
            raise ValueError(
                "Query embedding contains invalid values."
            )

        if (
            not isinstance(n_results, int)
            or isinstance(n_results, bool)
            or n_results < 1
        ):
            raise ValueError(
                "n_results must be a positive integer."
            )


        total_count = self.collection.count()
        if total_count == 0:
            return []

        effective_n = min(n_results, total_count)

        query_arguments = {
            "query_embeddings": [query_embedding],
            "n_results": effective_n,
            "include": [
                "documents",
                "metadatas",
                "distances"
            ]
        }

        # Apply metadata filtering when requested.
        if where is not None:
            query_arguments["where"] = where

        result = self.collection.query(**query_arguments)

        matches = []

        for index, chunk_id in enumerate(result["ids"][0]):
            matches.append({
                "id": chunk_id,
                "text": result["documents"][0][index],
                "metadata": result["metadatas"][0][index],
                "distance": result["distances"][0][index]
            })

        return matches

    def get_stats(self) -> Dict[str, Any]:
        """Return collection statistics."""

        return {
            "collection_name": self.collection.name,
            "total_chunks": self.collection.count(),
            "storage_path": str(self.vector_store_path)
        }


if __name__ == "__main__":
    store = VectorStore()

    print("ChromaDB initialized successfully.")
    print(store.get_stats())
