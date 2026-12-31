
"""
llm.py
OncoExplain: Evidence-grounded research assistant using Gemini,
ChromaDB retrieval, source-aware routing, and cross-encoder reranking.
"""

import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai
from google.genai import types

from retriever import Retriever
from reranker import Reranker

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# Load environment variables from backend/rag/.env
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH)

# Research paper filenames (must match ChromaDB metadata)

ADBNet_SOURCE = (
    "ADBNet_An_Attention-Guided_Deep_Broad_Convolutional_"
    "Neural_Network_for_the_Classification_of_Breast_"
    "Cancer_Histopathology_Images.pdf"
)

EFFNET_SOURCE = (
    "Hybrid_Deep_Learning_EfficientNetV2_and_Vision_"
    "Transformer_EffNetV2-ViT_Model_for_Breast_Cancer_"
    "Histopathological_Image_Classification.pdf"
)

class ResearchAssistant:
    """Retrieve, rerank and generate evidence-grounded answers."""

    def __init__(self, top_k: int = 5):

        api_key = os.getenv("GEMINI_API_KEY")
        self.model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        )
        raw_fallbacks = os.getenv(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
        )
        self.fallback_models = [
            m.strip() for m in raw_fallbacks.split(",")
            if m.strip() and m.strip() != self.model
        ]
        # Track the currently healthy model across calls to avoid burning
        # free-tier quota repeatedly on an overloaded/rate-limited primary.
        self._active_model = self.model

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not found. Check backend/rag/.env"
            )

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=30000,
                retry_options=types.HttpRetryOptions(
                    attempts=1,
                ),
            ),
        )

        # Retrieval and reranking components
        self.retriever = Retriever()
        self.reranker = Reranker()

        # Number of passages sent to Gemini
        self.top_k = top_k

        # Number of candidate passages retrieved initially
        self.candidate_top_k = 10

    # -----------------------------------------------------
    # Source identification
    # -----------------------------------------------------

    def _identify_sources(self, question: str) -> List[str]:
        """
        Identify explicitly mentioned research papers.

        If a paper is explicitly mentioned, restrict retrieval
        to that paper. Otherwise, use general retrieval.
        """

        question_lower = question.lower()

        sources = []

        if "adbnet" in question_lower:
            sources.append(ADBNet_SOURCE)

        if (
            "effnetv2-vit" in question_lower
            or "effnetv2 vit" in question_lower
            or "efficientnetv2" in question_lower
        ):
            sources.append(EFFNET_SOURCE)

        return sources

    def _build_source_queries(
        self,
        question: str,
        sources: List[str]
    ) -> Dict[str, str]:
        """
        Build source-focused sub-queries for multi-paper questions so each
        paper's key terminology is represented during retrieval and reranking.
        """
        q_lower = question.lower()
        is_arch_query = any(
            kw in q_lower
            for kw in (
                "architect", "approach", "design", "block",
                "component", "mechanism", "compare", "structure"
            )
        )

        source_queries: Dict[str, str] = {}
        for source in sources:
            if source == ADBNet_SOURCE:
                if is_arch_query:
                    source_queries[source] = (
                        "ADBNet architecture residual blocks Deep Broad Block "
                        "DB block modified CBAM attention mechanism"
                    )
                else:
                    source_queries[source] = f"ADBNet {question}"
            elif source == EFFNET_SOURCE:
                if is_arch_query:
                    source_queries[source] = (
                        "EffNetV2-ViT architecture EfficientNetV2 MBConv "
                        "Fused-MBConv Vision Transformer patches encoder"
                    )
                else:
                    source_queries[source] = f"EffNetV2-ViT {question}"
            else:
                source_queries[source] = question

        return source_queries

    # -----------------------------------------------------
    # Prompt construction
    # -----------------------------------------------------

    def _build_prompt(
        self,
        question: str,
        chunks: List[Dict[str, Any]]
    ) -> str:
        """Build an evidence-grounded prompt."""

        context_parts = []

        for index, chunk in enumerate(chunks, start=1):

            source = chunk.get("source", "Unknown")
            page = chunk.get("page_number", "Unknown")

            context_parts.append(
                f"""
[SOURCE {index}]
Filename: {source}
Page: {page}
Content:
{chunk["text"]}
"""
            )

        context = "\n".join(context_parts)

        prompt = f"""
You are OncoExplain Research Assistant, an AI assistant
that helps users understand scientific research papers
related to cancer detection, medical imaging, deep learning,
and explainable AI.

Answer the user's question using ONLY the research passages
provided below.

IMPORTANT RULES:

1. Base factual claims exclusively on the supplied passages.

2. Do not invent research findings, methods, statistics,
   experimental results, or citations.

3. Cite supporting passages using [1], [2], etc.

4. Each citation number must match its corresponding SOURCE.

5. Answer the exact question asked. Do not introduce
   unrelated statistics or experimental results.

6. If the user asks for a specific dataset, metric,
   architecture, or experimental condition, report only
   information that directly addresses that request.

7. If the requested information is absent, explicitly
   state that the supplied research passages do not
   contain sufficient information.

8. Do not substitute results from another dataset,
   model, or experimental configuration for the
   requested result.

9. You may explain technical concepts in simpler language,
   but do not introduce unsupported research claims.

10. Organize longer answers using headings or bullet points.

11. Do not present research findings as medical advice
    or a diagnosis.

RETRIEVED RESEARCH PASSAGES:

{context}

USER QUESTION:

{question}

Write a clear, technically accurate answer with citations.
"""

        return prompt

    # -----------------------------------------------------
    # Main question-answering pipeline
    # -----------------------------------------------------

    def answer_question(
        self,
        question: str,
        top_k: int = None
    ) -> Dict[str, Any]:
        """
        Complete pipeline:

        1. Identify research sources.
        2. Retrieve candidate passages.
        3. Rerank passages.
        4. Select unique evidence.
        5. Generate an answer using Gemini.
        6. Return citations and source metadata.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        number_of_chunks = (
            top_k if top_k is not None else self.top_k
        )

        if (
            not isinstance(number_of_chunks, int)
            or isinstance(number_of_chunks, bool)
            or number_of_chunks < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        # -------------------------------------------------
        # Step 1: Identify relevant research papers
        # -------------------------------------------------

        identified_sources = self._identify_sources(question)

        # -------------------------------------------------
        # Step 2: Retrieve, rerank, and select evidence
        # -------------------------------------------------

        if len(identified_sources) > 1:

            print(
                f"\nMulti-source balanced retrieval: "
                f"{len(identified_sources)} paper(s)"
            )

            source_queries = self._build_source_queries(
                question,
                identified_sources
            )
            per_source_k = max(self.candidate_top_k, 12)

            chunks = self.retriever.retrieve_from_sources(
                query=question,
                sources=identified_sources,
                top_k_per_source=per_source_k,
                source_queries=source_queries
            )

            if not chunks:
                return {
                    "question": question,
                    "answer": (
                        "I could not find relevant information in the "
                        "indexed research papers."
                    ),
                    "sources": []
                }

            print(f"\nRetrieved {len(chunks)} candidate passages.")

            source_to_reranked: Dict[str, List[Dict[str, Any]]] = {}
            for source in identified_sources:
                src_chunks = [c for c in chunks if c.get("source") == source]
                if src_chunks:
                    source_to_reranked[source] = self.reranker.rerank(
                        query=source_queries.get(source, question),
                        documents=src_chunks,
                        top_k=per_source_k
                    )

            effective_k = (
                number_of_chunks
                if top_k is not None
                else max(number_of_chunks, 3 * len(identified_sources))
            )

            selected_chunks = self.reranker.select_balanced_evidence(
                source_to_reranked=source_to_reranked,
                top_k=effective_k
            )

            print(
                f"Selected {len(selected_chunks)} balanced evidence passages."
            )

        else:

            if identified_sources:

                print(
                    f"\nSource-aware retrieval: "
                    f"{len(identified_sources)} paper(s)"
                )

                chunks = self.retriever.retrieve_from_sources(
                    query=question,
                    sources=identified_sources,
                    top_k_per_source=self.candidate_top_k
                )

            else:

                print(
                    "\nGeneral retrieval: "
                    "searching all indexed papers."
                )

                chunks = self.retriever.retrieve(
                    query=question,
                    top_k=self.candidate_top_k
                )

            if not chunks:
                return {
                    "question": question,
                    "answer": (
                        "I could not find relevant information in the "
                        "indexed research papers."
                    ),
                    "sources": []
                }

            print(
                f"\nRetrieved {len(chunks)} candidate passages."
            )

            reranked_chunks = self.reranker.rerank(
                query=question,
                documents=chunks,
                top_k=self.candidate_top_k
            )

            print(
                f"Reranked {len(reranked_chunks)} passages."
            )

            selected_chunks = self.reranker.select_evidence(
                reranked_documents=reranked_chunks,
                top_k=number_of_chunks
            )

            print(
                f"Selected {len(selected_chunks)} evidence passages."
            )

        # Optional debugging information
        print("\n=== SELECTED EVIDENCE DETAILS ===")

        for index, chunk in enumerate(selected_chunks, start=1):

            print(f"\nEvidence {index}")
            print(f"Source: {chunk.get('source')}")
            print(f"Page: {chunk.get('page_number')}")
            print(
                f"Rerank score: "
                f"{chunk.get('rerank_score')}"
            )
            print(f"Content:\n{chunk.get('text', '')}")
            print("-" * 70)

        if not selected_chunks:
            return {
                "question": question,
                "answer": (
                    "I could not find sufficiently useful evidence "
                    "in the indexed research papers."
                ),
                "sources": []
            }

        # -------------------------------------------------
        # Step 5: Build evidence-based prompt
        # -------------------------------------------------

        prompt = self._build_prompt(
            question,
            selected_chunks
        )

        # -------------------------------------------------
        # Step 6: Generate answer using Gemini
        # -------------------------------------------------

        candidate_models = [self._active_model] + [
            m for m in ([self.model] + self.fallback_models)
            if m != self._active_model
        ]
        response = None
        used_model = self._active_model
        last_error = None

        for idx, candidate_model in enumerate(candidate_models):
            try:
                response = self.client.interactions.create(
                    model=candidate_model,
                    input=prompt
                )
                used_model = candidate_model
                self._active_model = candidate_model
                break
            except Exception as exc:
                last_error = exc
                msg_lower = str(exc).lower()
                is_transient = isinstance(exc, TimeoutError) or any(
                    tok in msg_lower
                    for tok in (
                        "503", "429", "504",
                        "unavailable", "resource_exhausted",
                        "timeout", "timed out"
                    )
                )
                if not is_transient or idx == len(candidate_models) - 1:
                    raise
                print(
                    f"[WARN] Model '{candidate_model}' failed ({exc}). "
                    f"Switching session model to '{candidate_models[idx + 1]}'."
                )

        if response is None and last_error is not None:
            raise last_error

        answer = response.output_text

        if not answer:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        # -------------------------------------------------
        # Step 7: Prepare source references
        # -------------------------------------------------

        sources = []

        for index, chunk in enumerate(selected_chunks, start=1):

            sources.append({
                "citation": f"[{index}]",
                "filename": chunk.get("source", "Unknown"),
                "page_number": chunk.get("page_number"),
                "chunk_id": chunk.get("chunk_id"),
                "rerank_score": chunk.get("rerank_score")
            })

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "model_used": used_model
        }

# ---------------------------------------------------------
# Standalone testing
# ---------------------------------------------------------

if __name__ == "__main__":

    assistant = ResearchAssistant(top_k=5)

    question = (
         "Compare the architectures of ADBNet and "
    "EffNetV2-ViT. Explain their main components "
    "and how they process histopathological images."
    )

    print("\n=== OncoExplain Research Assistant ===")
    print(f"\nQuestion: {question}")
    print("\nGenerating answer using Gemini...\n")

    result = assistant.answer_question(question)

    print("\n" + "=" * 70)
    print("GENERATED ANSWER")
    print("=" * 70)

    print(result["answer"])

    print("\n" + "=" * 70)
    print("RETRIEVED SOURCES")
    print("=" * 70)

    for source in result["sources"]:

        print(
            f'{source["citation"]} '
            f'{source["filename"]}, '
            f'Page {source["page_number"]}, '
            f'Rerank score: {source["rerank_score"]:.4f}'
        )

    print("\nOncoExplain Research Assistant test completed.")