"""
paper_analyzer.py
ResearchMind AI: Structured Research Paper Analyzer.

Reads PDF files using `ingestion.py`, extracts structured metadata and technical
details using the existing Gemini configuration in `backend/rag/.env`, validates
the response against a Pydantic schema, and saves one JSON file per paper inside
`backend/rag/paper_analyses/`.
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

try:
    from .ingestion import DEFAULT_DOCUMENTS_DIR, extract_pdf_pages
except ImportError:
    from ingestion import DEFAULT_DOCUMENTS_DIR, extract_pdf_pages


BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
DEFAULT_OUTPUT_DIR = BASE_DIR / "paper_analyses"
MAX_PAPER_CHARS = 90000


# ---------------------------------------------------------
# Structured Output Schema (Pydantic)
# ---------------------------------------------------------

class ResearchProblemAndObjectives(BaseModel):
    problem_statement: Optional[str] = None
    objectives: List[str] = Field(default_factory=list)


class DatasetAndPreprocessing(BaseModel):
    datasets: List[str] = Field(default_factory=list)
    preprocessing_steps: List[str] = Field(default_factory=list)


class ModelArchitectureAndMethodology(BaseModel):
    proposed_model: Optional[str] = None
    architecture_components: List[str] = Field(default_factory=list)
    methodology_summary: Optional[str] = None


class TrainingConfigurationAndHyperparameters(BaseModel):
    optimizer: Optional[str] = None
    loss_function: Optional[str] = None
    learning_rate: Optional[str] = None
    batch_size: Optional[str] = None
    epochs: Optional[str] = None
    hardware_or_framework: Optional[str] = None
    other_hyperparameters: Dict[str, str] = Field(default_factory=dict)


class EvaluationMetricsAndResults(BaseModel):
    metrics_used: List[str] = Field(default_factory=list)
    key_results: List[str] = Field(default_factory=list)


class LimitationsAndFutureWork(BaseModel):
    limitations: List[str] = Field(default_factory=list)
    future_work: List[str] = Field(default_factory=list)


class PaperAnalysis(BaseModel):
    source_filename: str
    title: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    publication_year: Optional[int] = None
    research_problem_and_objectives: ResearchProblemAndObjectives = Field(
        default_factory=ResearchProblemAndObjectives
    )
    dataset_and_preprocessing: DatasetAndPreprocessing = Field(
        default_factory=DatasetAndPreprocessing
    )
    model_architecture_and_methodology: ModelArchitectureAndMethodology = Field(
        default_factory=ModelArchitectureAndMethodology
    )
    training_configuration_and_hyperparameters: TrainingConfigurationAndHyperparameters = Field(
        default_factory=TrainingConfigurationAndHyperparameters
    )
    evaluation_metrics_and_results: EvaluationMetricsAndResults = Field(
        default_factory=EvaluationMetricsAndResults
    )
    limitations_and_future_work: LimitationsAndFutureWork = Field(
        default_factory=LimitationsAndFutureWork
    )


# ---------------------------------------------------------
# JSON Extraction & Validation Helpers
# ---------------------------------------------------------

def _extract_json_text(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost JSON object."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("Gemini returned an empty response.")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        cleaned = cleaned[first_brace : last_brace + 1]

    return cleaned


def parse_and_validate_analysis(raw_text: str, source_filename: str) -> Dict[str, Any]:
    """Parse Gemini output as JSON and validate against `PaperAnalysis`."""
    json_str = _extract_json_text(raw_text)
    payload = json.loads(json_str)
    if not isinstance(payload, dict):
        raise ValueError("Parsed JSON root must be an object.")

    payload["source_filename"] = source_filename
    validated = PaperAnalysis.model_validate(payload)
    return validated.model_dump()


def _format_pages_for_prompt(pages: List[Dict[str, Any]], max_chars: int = MAX_PAPER_CHARS) -> str:
    """Combine extracted pages with page markers, staying within `max_chars`."""
    sections = []
    current_len = 0

    for page in pages:
        page_num = page.get("metadata", {}).get("page_number", "?")
        text = page.get("text", "").strip()
        if not text:
            continue

        block = f"[Page {page_num}]\n{text}\n"
        if current_len + len(block) > max_chars:
            remaining = max_chars - current_len
            if remaining > 200:
                sections.append(block[:remaining] + "\n...[TRUNCATED]")
            break

        sections.append(block)
        current_len += len(block)

    return "\n".join(sections)


# ---------------------------------------------------------
# Paper Analyzer
# ---------------------------------------------------------

class PaperAnalyzer:
    """Analyze research PDFs into validated structured JSON files."""

    def __init__(self, output_dir: Optional[Union[str, Path]] = None):
        load_dotenv(ENV_PATH)

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not found. Check backend/rag/.env"
            )

        self.model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        raw_fallbacks = os.getenv(
            "GEMINI_FALLBACK_MODELS",
            "gemini-3.5-flash-lite,gemini-3.1-flash-lite",
        )
        self.fallback_models = [
            m.strip() for m in raw_fallbacks.split(",")
            if m.strip() and m.strip() != self.model
        ]
        self._active_model = self.model

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=30000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

        self.output_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _build_prompt(self, filename: str, paper_text: str) -> str:
        schema_json = json.dumps(PaperAnalysis.model_json_schema(), indent=2)
        return (
            "You are ResearchMind AI, a scientific research paper extraction assistant.\n"
            "Extract structured information strictly from the provided paper text.\n\n"
            "RULES:\n"
            "1. Report ONLY facts explicitly stated in the supplied paper text.\n"
            "2. Do NOT guess or invent missing details. If a field is not stated in the paper, "
            "use null for scalar fields, [] for list fields, or {} for object fields.\n"
            "3. Return ONLY valid JSON matching the schema below, with no extra commentary.\n"
            f'4. Set "source_filename" to "{filename}".\n\n'
            f"JSON SCHEMA:\n{schema_json}\n\n"
            f"PAPER TEXT ({filename}):\n{paper_text}\n"
        )

    def _call_gemini(self, prompt: str) -> str:
        """Call Gemini using the active model with automatic fallback on transient errors."""
        candidate_models = [self._active_model] + [
            m for m in ([self.model] + self.fallback_models)
            if m != self._active_model
        ]

        last_error: Optional[Exception] = None
        for idx, candidate_model in enumerate(candidate_models):
            try:
                response = self.client.interactions.create(
                    model=candidate_model,
                    input=prompt,
                )
                self._active_model = candidate_model
                return response.output_text or ""
            except Exception as exc:
                last_error = exc
                msg_lower = str(exc).lower()
                is_transient = isinstance(exc, TimeoutError) or any(
                    tok in msg_lower
                    for tok in (
                        "503", "429", "504",
                        "unavailable", "resource_exhausted",
                        "timeout", "timed out",
                    )
                )
                if not is_transient or idx == len(candidate_models) - 1:
                    raise
                print(
                    f"[WARN] Model '{candidate_model}' failed ({exc}). "
                    f"Switching to '{candidate_models[idx + 1]}'."
                )

        if last_error is not None:
            raise last_error
        raise RuntimeError("No Gemini models available.")

    def get_output_path(self, pdf_path: Union[str, Path]) -> Path:
        """Map `<name>.pdf` to `paper_analyses/<name>.json`."""
        return self.output_dir / f"{Path(pdf_path).stem}.json"

    def analyze_pdf(
        self,
        pdf_path: Union[str, Path],
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Extract, validate, and save structured JSON analysis for a single PDF."""
        path = Path(pdf_path)
        out_path = self.get_output_path(path)

        if not overwrite and out_path.exists():
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                validated = PaperAnalysis.model_validate(cached).model_dump()
                return {
                    "status": "skipped_existing",
                    "output_path": str(out_path),
                    "analysis": validated,
                }
            except (json.JSONDecodeError, ValidationError, OSError):
                pass

        pages = extract_pdf_pages(path)
        if pages is None:
            return {
                "status": "error",
                "filename": path.name,
                "error": f"Could not read PDF file: {path.name}",
            }

        if not pages:
            return {
                "status": "error",
                "filename": path.name,
                "error": f"PDF contains no extractable text: {path.name}",
            }

        paper_text = _format_pages_for_prompt(pages)
        prompt = self._build_prompt(path.name, paper_text)

        try:
            raw_output = self._call_gemini(prompt)
            analysis = parse_and_validate_analysis(raw_output, path.name)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            return {
                "status": "error",
                "filename": path.name,
                "error": f"Invalid or malformed JSON from Gemini: {exc}",
            }
        except Exception as exc:
            return {
                "status": "error",
                "filename": path.name,
                "error": f"Gemini API error: {exc}",
            }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)

        return {
            "status": "success",
            "output_path": str(out_path),
            "analysis": analysis,
        }

    def analyze_directory(
        self,
        documents_dir: Optional[Union[str, Path]] = None,
        overwrite: bool = False,
        limit: Optional[int] = None,
        paper_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Analyze all PDFs in `documents_dir` and save each result to `paper_analyses/`."""
        target_dir = Path(documents_dir) if documents_dir is not None else DEFAULT_DOCUMENTS_DIR
        if not target_dir.exists():
            print(f"[WARNING] Documents directory not found: {target_dir}")
            return []

        pdf_files = sorted(
            p for p in target_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".pdf"
        )

        if paper_filter:
            needle = paper_filter.lower()
            pdf_files = [p for p in pdf_files if needle in p.name.lower()]

        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be greater than zero.")
            pdf_files = pdf_files[:limit]

        results: List[Dict[str, Any]] = []
        for idx, pdf_path in enumerate(pdf_files, start=1):
            print(f"[{idx}/{len(pdf_files)}] Analyzing: {pdf_path.name}")
            res = self.analyze_pdf(pdf_path, overwrite=overwrite)
            results.append(res)

            if res["status"] == "error":
                print(f"  [ERROR] {res['error']}")
            else:
                print(f"  [{res['status'].upper()}] Saved -> {res['output_path']}")

        return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ResearchMind AI: Analyze research PDFs into structured JSON."
    )
    parser.add_argument(
        "--documents-dir",
        type=str,
        default=None,
        help="Path to PDF directory (defaults to backend/rag/documents/).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Path to output JSON directory (defaults to backend/rag/paper_analyses/).",
    )
    parser.add_argument(
        "--paper",
        type=str,
        default=None,
        help="Optional substring filter to analyze matching PDF filename(s).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of PDFs to process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-analyze PDFs even if output JSON already exists.",
    )
    args = parser.parse_args()

    analyzer = PaperAnalyzer(output_dir=args.output_dir)
    results = analyzer.analyze_directory(
        documents_dir=args.documents_dir,
        overwrite=args.overwrite,
        limit=args.limit,
        paper_filter=args.paper,
    )

    succeeded = sum(1 for r in results if r["status"] in ("success", "skipped_existing"))
    failed = sum(1 for r in results if r["status"] == "error")
    print(f"\nCompleted: {succeeded}/{len(results)} succeeded, {failed} failed.")


if __name__ == "__main__":
    main()
