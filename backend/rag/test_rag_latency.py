
"""
Measure local OncoExplain RAG pipeline latency.

Measures:
1. Retriever initialization
2. Reranker initialization
3. Embedding + ChromaDB retrieval
4. Cross-encoder reranking
5. Evidence selection

No Gemini API calls are made.
"""

import sys
import time
from pathlib import Path

# Ensure imports work when executed from the backend directory.
RAG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RAG_DIR))

from retriever import Retriever
from reranker import Reranker


def measure_time(label, function):
    """Execute a function and measure its execution time."""

    start = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - start

    print(f"{label}: {elapsed:.4f} seconds")

    return result, elapsed


def main():

    question = (
        "Explain the Deep Broad Block in ADBNet, including "
        "how it extracts multi-scale features and how it "
        "contributes to breast histopathology image classification."
    )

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

    print("\n======================================")
    print(" ONCOEXPLAIN RAG LATENCY TEST")
    print("======================================")

    print("\nQuestion:", question)

    # 1. Initialize Retriever
    retriever, retriever_init_time = measure_time(
        "Retriever initialization",
        lambda: Retriever()
    )

    # 2. Initialize Reranker
    reranker, reranker_init_time = measure_time(
        "Reranker initialization",
        lambda: Reranker()
    )

    # 3. Retrieve candidates from both papers
    candidates, retrieval_time = measure_time(
        "Document retrieval",
        lambda: retriever.retrieve_from_sources(
            query=question,
            sources=[adbnet_source, effnet_source],
            top_k_per_source=10
        )
    )

    print(f"Retrieved candidates: {len(candidates)}")

    if not candidates:
        print("\nNo documents retrieved. Stopping test.")
        return

    # 4. Rerank retrieved candidates
    reranked, reranking_time = measure_time(
        "Cross-encoder reranking",
        lambda: reranker.rerank(
            query=question,
            documents=candidates,
            top_k=10
        )
    )

    print(f"Reranked candidates: {len(reranked)}")

    # 5. Select final evidence
    evidence, selection_time = measure_time(
        "Evidence selection",
        lambda: reranker.select_evidence(
            reranked_documents=reranked,
            top_k=6
        )
    )

    print(f"Selected evidence passages: {len(evidence)}")

    # 6. Report timings
    local_processing_time = (
        retrieval_time
        + reranking_time
        + selection_time
    )

    print("\n======================================")
    print(" LATENCY SUMMARY")
    print("======================================")

    print(f"Retriever initialization : {retriever_init_time:.4f} s")
    print(f"Reranker initialization  : {reranker_init_time:.4f} s")
    print(f"Retrieval                : {retrieval_time:.4f} s")
    print(f"Reranking                : {reranking_time:.4f} s")
    print(f"Evidence selection       : {selection_time:.4f} s")

    print("--------------------------------------")
    print(f"Total local processing   : {local_processing_time:.4f} s")

    print("\nNote: Model initialization is excluded from")
    print("the local processing total.")

    print("\n======================================")
    print(" LATENCY TEST COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
