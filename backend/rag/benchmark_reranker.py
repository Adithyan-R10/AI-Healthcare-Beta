
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retriever import Retriever
from reranker import Reranker

question = (
    "Explain the Deep Broad Block in ADBNet, including "
    "how it extracts multi-scale features and contributes "
    "to breast histopathology image classification."
)

sources = [
    "ADBNet_An_Attention-Guided_Deep_Broad_Convolutional_"
    "Neural_Network_for_the_Classification_of_Breast_"
    "Cancer_Histopathology_Images.pdf",
    "Hybrid_Deep_Learning_EfficientNetV2_and_Vision_"
    "Transformer_EffNetV2-ViT_Model_for_Breast_Cancer_"
    "Histopathological_Image_Classification.pdf"
]

print("Loading models...")
retriever = Retriever()
reranker = Reranker()

print("\nRetrieving candidates...")
documents = retriever.retrieve_from_sources(
    query=question,
    sources=sources,
    top_k_per_source=10
)

print(f"Retrieved: {len(documents)} passages")

# Warm-up: exclude initial inference overhead.
reranker.model.predict(
    [[question, documents[0]["text"]]],
    show_progress_bar=False
)

print("\n=== Reranker Batch Benchmark ===")

for batch_size in [1, 2, 4, 8, 16, 32]:

    start = time.perf_counter()

    scores = reranker.model.predict(
        [[question, doc["text"]] for doc in documents],
        batch_size=batch_size,
        show_progress_bar=False
    )

    elapsed = time.perf_counter() - start

    print(
        f"Batch size {batch_size:2d}: "
        f"{elapsed:.4f} seconds | "
        f"Scored: {len(scores)} passages"
    )

print("\nBenchmark completed.")
