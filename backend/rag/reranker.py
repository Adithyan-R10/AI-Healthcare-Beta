
"""
reranker.py
Stage 8: Rerank and select relevant research passages.
"""

from typing import Any, Dict, List
from collections import Counter

from sentence_transformers import CrossEncoder

class Reranker:
    """Rerank and select relevant research passages."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        print(f"Loading reranker model: {model_name}")

        self.model = CrossEncoder(
            model_name,
            device="cpu",
            max_length=512
        )

        print("Reranker model loaded successfully.")

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Score and sort retrieved passages.
        Higher scores indicate greater relevance.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if not documents:
            return []

        for document in documents:
            if not isinstance(document, dict):
                raise ValueError("Every document must be a dictionary.")

            if not isinstance(document.get("text"), str):
                raise ValueError("Every document must contain text.")

        pairs = [
            [query, document["text"]]
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=4,
            show_progress_bar=False
        )

        reranked_documents = []

        for document, score in zip(documents, scores):
            updated_document = document.copy()
            updated_document["rerank_score"] = float(score)
            reranked_documents.append(updated_document)

        reranked_documents.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked_documents[:top_k]

    def select_evidence(
        self,
        reranked_documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Select the highest-ranked unique passages for the LLM.

        Duplicate chunk IDs are removed.
        No fixed relevance threshold is applied yet.
        """

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if not reranked_documents:
            return []

        selected_documents = []
        seen_chunk_ids = set()
        seen_texts = set()

        for document in reranked_documents:

            chunk_id = document.get("chunk_id")
            text = document.get("text", "")

            normalized_text = " ".join(text.lower().split())

            # Remove duplicate chunks.
            if chunk_id and chunk_id in seen_chunk_ids:
                continue

            # Also remove identical text with different IDs.
            if normalized_text in seen_texts:
                continue

            if chunk_id:
                seen_chunk_ids.add(chunk_id)

            seen_texts.add(normalized_text)

            selected_documents.append(document)

            if len(selected_documents) >= top_k:
                break

        return selected_documents

    def select_balanced_evidence(
        self,
        source_to_reranked: Dict[str, List[Dict[str, Any]]],
        top_k: int = 6
    ) -> List[Dict[str, Any]]:
        """
        Select unique passages in round-robin order across sources so no paper
        crowds out another in multi-paper comparisons.
        """

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if not source_to_reranked:
            return []

        selected_documents: List[Dict[str, Any]] = []
        seen_chunk_ids = set()
        seen_texts = set()
        pointers = {source: 0 for source in source_to_reranked}

        while len(selected_documents) < top_k:
            added_this_round = False

            for source, docs in source_to_reranked.items():
                idx = pointers[source]
                while idx < len(docs):
                    doc = docs[idx]
                    idx += 1

                    chunk_id = doc.get("chunk_id")
                    text = doc.get("text", "")
                    normalized_text = " ".join(text.lower().split())

                    if chunk_id and chunk_id in seen_chunk_ids:
                        continue
                    if normalized_text in seen_texts:
                        continue

                    if chunk_id:
                        seen_chunk_ids.add(chunk_id)
                    seen_texts.add(normalized_text)
                    selected_documents.append(doc)
                    added_this_round = True
                    break

                pointers[source] = idx
                if len(selected_documents) >= top_k:
                    break

            if not added_this_round:
                break

        return selected_documents


if __name__ == "__main__":

    from retriever import Retriever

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

    # Focused questions for each research paper.
    adbnet_question = (
        "Describe the ADBNet architecture, focusing on its "
        "residual blocks, Deep Broad Block, modified CBAM "
        "attention mechanism, and how these components work together."
    )

    effnet_question = (
        "Explain the architecture of the proposed EffNetV2-ViT "
    "model. Describe how EfficientNetV2 extracts image features "
    "using MBConv and Fused-MBConv blocks, and how these features "
    "are processed by the Vision Transformer using image patches, "
    "linear embeddings, positional embeddings, a Transformer "
    "encoder, and a learnable classification token. "
    "Explain the complete feature extraction and classification "
    "pipeline rather than reporting experimental accuracy."
    )

    print("\n=== OncoExplain: Focused Evidence Retrieval ===")

    retriever = Retriever()
    reranker = Reranker()

    # Retrieve passages separately from each paper.
    adbnet_candidates = retriever.retrieve_from_sources(
        query=adbnet_question,
        sources=[adbnet_source],
        top_k_per_source=10
    )

    effnet_candidates = retriever.retrieve_from_sources(
        query=effnet_question,
        sources=[effnet_source],
        top_k_per_source=10
    )

    print("\n=== Candidate Counts ===")
    print(f"ADBNet: {len(adbnet_candidates)}")
    print(f"EffNetV2-ViT: {len(effnet_candidates)}")

    # Rerank each paper using its own focused question.
    adbnet_reranked = reranker.rerank(
        query=adbnet_question,
        documents=adbnet_candidates,
        top_k=10
    )

    effnet_reranked = reranker.rerank(
        query=effnet_question,
        documents=effnet_candidates,
        top_k=10
    )

    # Select the best three unique passages from each paper.
    adbnet_evidence = reranker.select_evidence(
        reranked_documents=adbnet_reranked,
        top_k=3
    )

    effnet_evidence = reranker.select_evidence(
        reranked_documents=effnet_reranked,
        top_k=3
    )

    selected_evidence = adbnet_evidence + effnet_evidence

    # Display selected evidence.
    print("\n=== Selected ADBNet Evidence ===")

    for rank, document in enumerate(adbnet_evidence, start=1):
        print(f"\nEvidence {rank}")
        print(f"Page: {document['page_number']}")
        print(f"Score: {document['rerank_score']:.4f}")
        print(f"Content: {document['text'][:500]}...")

    print("\n=== Selected EffNetV2-ViT Evidence ===")

    for rank, document in enumerate(effnet_evidence, start=1):
        print(f"\nEvidence {rank}")
        print(f"Page: {document['page_number']}")
        print(f"Score: {document['rerank_score']:.4f}")
        print(f"Content: {document['text'][:500]}...")

    print("\n=== Final Evidence Summary ===")
    print(f"ADBNet passages: {len(adbnet_evidence)}")
    print(f"EffNetV2-ViT passages: {len(effnet_evidence)}")
    print(f"Total selected: {len(selected_evidence)}")

    print("\nFocused evidence retrieval test completed.")
