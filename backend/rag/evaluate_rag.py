
import json
import re
import argparse
import os
from pathlib import Path

from llm import ResearchAssistant


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation_dataset.json"
RESULTS_PATH = BASE_DIR / "evaluation_results.json"
TEMP_RESULTS_PATH = BASE_DIR / "evaluation_results.tmp"


# --------------------------------------------------
# FILE HANDLING
# --------------------------------------------------

def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_previous_results():
    if not RESULTS_PATH.exists():
        return {}

    try:
        with open(RESULTS_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        return {
            result["id"]: result
            for result in data.get("results", [])
        }

    except (json.JSONDecodeError, OSError) as error:
        raise RuntimeError(
            f"Could not read previous results: {error}"
        )


def save_results(results, dataset):
    successful = [
        result for result in results.values()
        if not result.get("evaluation_failed", False)
    ]

    failed = [
        result for result in results.values()
        if result.get("evaluation_failed", False)
    ]

    evaluated = len(successful)
    total = len(dataset)

    source_passes = sum(
        result["source_passed"]
        for result in successful
    )

    answer_passes = sum(
        result["answer_check_passed"]
        for result in successful
    )

    citation_passes = sum(
        result["citation_checks"]["citation_valid"]
        for result in successful
    )

    combined_passes = sum(
        result["source_passed"]
        and result["answer_check_passed"]
        and result["citation_checks"]["citation_valid"]
        for result in successful
    )

    summary = {
        "total_questions": total,
        "successfully_evaluated": evaluated,
        "evaluation_errors": len(failed),
        "not_yet_evaluated": total - evaluated - len(failed),
        "source_passes": source_passes,
        "answer_check_passes": answer_passes,
        "citation_passes": citation_passes,
        "combined_passes": combined_passes,
        "source_pass_rate": round(source_passes / evaluated, 2)
        if evaluated else None,
        "answer_check_pass_rate": round(answer_passes / evaluated, 2)
        if evaluated else None,
        "citation_pass_rate": round(citation_passes / evaluated, 2)
        if evaluated else None,
        "combined_pass_rate": round(combined_passes / evaluated, 2)
        if evaluated else None,
        "evaluation_coverage": round(evaluated / total, 2)
        if total else 0
    }

    output = {
        "summary": summary,
        "results": [
            results[item["id"]]
            for item in dataset
            if item["id"] in results
        ]
    }

    # Write to a temporary file first to avoid corrupting
    # the previous results if saving is interrupted.
    with open(TEMP_RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    os.replace(TEMP_RESULTS_PATH, RESULTS_PATH)

    return summary


# --------------------------------------------------
# SOURCE CHECKING
# --------------------------------------------------

def check_expected_sources(expected_sources, retrieved_sources):

    source_aliases = {
        "ADBNet": ["adbnet"],
        "EffNetV2-ViT": ["effnetv2-vit", "efficientnetv2"]
    }

    retrieved_filenames = [
        str(source.get("filename", source.get("source", ""))).lower()
        for source in retrieved_sources
    ]

    results = {}

    for expected in expected_sources:
        aliases = source_aliases.get(expected, [expected.lower()])

        results[expected] = any(
            alias in filename
            for alias in aliases
            for filename in retrieved_filenames
        )

    return results


# --------------------------------------------------
# FACT CHECKING
# --------------------------------------------------

def check_expected_facts(expected_facts, answer):

    answer_norm = " ".join(answer.lower().split())

    if not expected_facts:
        return {
            "matched": 0,
            "total": 0,
            "coverage": None,
            "matched_details": [],
            "missing_facts": []
        }

    matched_details = []
    missing_facts = []

    for item in expected_facts:

        if isinstance(item, str):
            alternatives = [item]
            label = item

        elif isinstance(item, list):
            alternatives = [str(alt) for alt in item]
            label = alternatives[0] if alternatives else ""

        elif isinstance(item, dict) and "any_of" in item:
            alternatives = [str(alt) for alt in item["any_of"]]
            label = str(
                item.get("label", alternatives[0] if alternatives else "")
            )

        else:
            alternatives = [str(item)]
            label = str(item)

        hit = next(
            (
                alt for alt in alternatives
                if " ".join(alt.lower().split()) in answer_norm
            ),
            None
        )

        if hit is not None:
            matched_details.append({
                "fact": label,
                "matched_phrase": hit
            })
        else:
            missing_facts.append(label)

    matched_count = len(matched_details)
    total_count = len(expected_facts)

    return {
        "matched": matched_count,
        "total": total_count,
        "coverage": round(matched_count / total_count, 2),
        "matched_details": matched_details,
        "missing_facts": missing_facts
    }


# --------------------------------------------------
# CITATION CHECKING
# --------------------------------------------------

def check_citations(answer, retrieved_sources, answerable):

    cited_nums = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for num_str in group.split(","):
            cited_nums.append(int(num_str.strip()))

    max_idx = len(retrieved_sources)

    out_of_range = sorted({
        n for n in cited_nums if n < 1 or n > max_idx
    })

    valid_citations = sorted({
        n for n in cited_nums if 1 <= n <= max_idx
    })

    if answerable:
        citation_valid = (
            len(valid_citations) > 0
            and len(out_of_range) == 0
        )
    else:
        citation_valid = len(out_of_range) == 0

    return {
        "cited_indices": sorted(set(cited_nums)),
        "out_of_range_citations": out_of_range,
        "citation_valid": citation_valid
    }


# --------------------------------------------------
# ABSTENTION CHECKING
# --------------------------------------------------

def check_abstention(answer):

    abstention_phrases = [
        "not contain",
        "not mentioned",
        "not available",
        "insufficient information",
        "insufficient evidence",
        "cannot find",
        "does not provide",
        "not specified",
        "not reported",
        "not stated",
        "unable to determine"
    ]

    answer_lower = answer.lower()

    return any(
        phrase in answer_lower
        for phrase in abstention_phrases
    )


# --------------------------------------------------
# ERROR CLASSIFICATION
# --------------------------------------------------

def classify_error(error):

    message = str(error).lower()

    if "429" in message or "resource_exhausted" in message:
        return "rate_limit_or_quota"

    if "503" in message or "service_unavailable" in message:
        return "service_unavailable"

    if "timeout" in message or isinstance(error, TimeoutError):
        return "timeout"

    return "other"


# --------------------------------------------------
# QUESTION EVALUATION
# --------------------------------------------------

def evaluate_question(assistant, item):

    question_id = item["id"]
    question = item["question"]

    print("\n" + "=" * 70)
    print(f"Evaluating {question_id}")
    print(f"Question: {question}")
    print("=" * 70)

    response = assistant.answer_question(question)

    answer = response.get("answer", "")
    sources = response.get("sources", [])

    source_checks = check_expected_sources(
        item["expected_sources"],
        sources
    )

    source_passed = all(source_checks.values())

    fact_checks = check_expected_facts(
        item["expected_facts"],
        answer
    )

    abstained = check_abstention(answer)

    citation_checks = check_citations(
        answer,
        sources,
        item["answerable"]
    )

    if item["answerable"]:
        answer_check = (
            fact_checks["coverage"] is not None
            and fact_checks["coverage"] == 1.0
        )
    else:
        answer_check = abstained

    result = {
        "id": question_id,
        "category": item["category"],
        "question": question,
        "evaluation_status": "success",
        "expected_answerable": item["answerable"],
        "answer": answer,
        "source_checks": source_checks,
        "source_passed": source_passed,
        "fact_checks": fact_checks,
        "citation_checks": citation_checks,
        "abstained": abstained,
        "answer_check_passed": answer_check,
        "retrieved_sources": sources
    }

    print("\nGenerated answer:")
    print(answer)

    print("\nSource checks:")
    print(source_checks)

    print("\nFact checks:")
    print(fact_checks)

    print("\nCitation checks:")
    print(citation_checks)

    print(
        "\nEvaluation result:",
        "PASS" if (
            source_passed
            and answer_check
            and citation_checks["citation_valid"]
        ) else "REVIEW"
    )

    return result


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the Research RAG pipeline."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions."
    )

    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry only failed or previously unevaluated questions."
    )

    args = parser.parse_args()

    dataset = load_dataset()

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be greater than zero.")

        dataset = dataset[:args.limit]

    print("\n=== Research RAG Evaluation ===")
    print(f"Questions in this run: {len(dataset)}")

    results = load_previous_results() if args.retry_failed else {}

    if args.retry_failed:
        print("Retry mode enabled.")

    pending_items = []

    for item in dataset:

        previous = results.get(item["id"])

        if (
            args.retry_failed
            and previous is not None
            and not previous.get("evaluation_failed", False)
        ):
            print(f"Skipping {item['id']}: already evaluated.")
            continue

        pending_items.append(item)

    print(f"Questions to evaluate: {len(pending_items)}")

    if not pending_items:
        summary = save_results(results, dataset)

        print("\nNo questions need evaluation.")
        print("\nFINAL SUMMARY")

        for key, value in summary.items():
            print(f"{key}: {value}")

        return

    assistant = ResearchAssistant()

    for item in pending_items:

        try:
            result = evaluate_question(assistant, item)
            results[item["id"]] = result

        except Exception as error:

            error_type = classify_error(error)

            print(f"\nERROR evaluating {item['id']}: {error}")
            print(f"Error category: {error_type}")

            results[item["id"]] = {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "evaluation_status": "error",
                "evaluation_failed": True,
                "error_type": error_type,
                "error": str(error)
            }

        # Save after every question, whether successful or failed.
        summary = save_results(results, dataset)

        print(
            f"\nProgress: {summary['successfully_evaluated']}/"
            f"{summary['total_questions']} successfully evaluated."
        )

    print("\n" + "=" * 70)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nDetailed results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
