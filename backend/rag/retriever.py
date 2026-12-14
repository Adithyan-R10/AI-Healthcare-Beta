
"""
retriever.py
Stage 5: Retrieve relevant research chunks from ChromaDB.
"""

from typing import Any, Dict, List, Optional

from embeddings import embed_query
from vector_store import VectorStore


class Retriever:
    """Retrieve relevant document chunks using semantic similarity."""

    def __init__(self):
        self.vector_store = VectorStore()

    def _format_results(
        self,
        results: List[Dict[str, Any]],
        starting_rank: int = 1
    ) -> List[Dict[str, Any]]:
        """Format ChromaDB results into a consistent structure."""

        retrieved_chunks = []

        for rank, result in enumerate(results, start=starting_rank):
            metadata = result.get("metadata") or {}

            retrieved_chunks.append({
                "rank": rank,
                "chunk_id": result["id"],
                "text": result["text"],
                "source": metadata.get("filename", "Unknown"),
                "page_number": metadata.get("page_number"),
                "distance": result["distance"]
            })

        return retrieved_chunks

    def retrieve(
        self,
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant chunks across all documents.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        query_embedding = embed_query(query)

        results = self.vector_store.search(
            query_embedding=query_embedding,
            n_results=top_k
        )

        return self._format_results(results)

    def retrieve_from_sources(
        self,
        query: str,
        sources: List[str],
        top_k_per_source: int = 5,
        source_queries: Optional[Dict[str, str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks from specified PDF sources.

        If `source_queries` is provided, each source uses its tailored query
        (falling back to `query` when a source is not in `source_queries`),
        and identical queries share a single embedding call.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not isinstance(sources, list) or not sources:
            raise ValueError("At least one source must be provided.")

        if any(not isinstance(source, str) or not source.strip()
               for source in sources):
            raise ValueError("Every source must be a non-empty string.")

        if len(sources) != len(set(sources)):
            raise ValueError("Duplicate sources are not allowed.")

        if (
            not isinstance(top_k_per_source, int)
            or isinstance(top_k_per_source, bool)
            or top_k_per_source < 1
        ):
            raise ValueError("top_k_per_source must be a positive integer.")

        if source_queries is not None and not isinstance(source_queries, dict):
            raise ValueError("source_queries must be a dictionary mapping source to query.")

        embedding_cache: Dict[str, List[float]] = {}
        all_results = []

        for source in sources:
            effective_query = (
                source_queries.get(source, query)
                if source_queries is not None
                else query
            )
            if not isinstance(effective_query, str) or not effective_query.strip():
                raise ValueError(f"Query for source '{source}' cannot be empty.")

            if effective_query not in embedding_cache:
                embedding_cache[effective_query] = embed_query(effective_query)

            print(f"\nSearching source: {source}")

            results = self.vector_store.search(
                query_embedding=embedding_cache[effective_query],
                n_results=top_k_per_source,
                where={"filename": source}
            )

            print(f"Retrieved {len(results)} passages.")

            all_results.extend(results)

        # Remove duplicate chunks, if any.
        unique_results = {
            result["id"]: result
            for result in all_results
        }

        # Lower cosine distance means greater similarity.
        sorted_results = sorted(
            unique_results.values(),
            key=lambda result: result["distance"]
        )

        return self._format_results(sorted_results)


if __name__ == "__main__":

    retriever = Retriever()

    adbnet_source = (
        "ADBNet_An_Attention-Guided_Deep_Broad_Convolutional_"
        "Neural_Network_for_the_Classification_of_Breast_"
        "Cancer_Histopathology_Images.pdf"
    )

    effnet_source = (
        "Hybrid_Deep_Learning_EfficientNetV2_and_Vision_"
        "Transformer_EffNetV2-ViT_Model_for_Breast_Cancer_"
        "Histopathological_Image_Classification.pdf"
    )

    question = (
        "Explain the Deep Broad Block in ADBNet, including "
    "how it extracts multi-scale features and how it "
    "contributes to breast histopathology image classification."
    )

    print("\n=== OncoExplain: Architecture Retrieval Test ===")
    print(f"\nQuestion: {question}")

    results = retriever.retrieve_from_sources(
        query=question,
        sources=[adbnet_source, effnet_source],
        top_k_per_source=5
    )

    print("\n=== Retrieved Results ===")

    for result in results:
        print(f"\n--- Result {result['rank']} ---")
        print(f"Source   : {result['source']}")
        print(f"Page     : {result['page_number']}")
        print(f"Distance : {result['distance']:.4f}")
        print(f"Chunk ID : {result['chunk_id']}")
        print(f"Content  : {result['text'][:700]}...")

    print(f"\nTotal retrieved chunks: {len(results)}")
