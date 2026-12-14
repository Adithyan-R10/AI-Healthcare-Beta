
import json
import re
import argparse
from pathlib import Path

from llm import ResearchAssistant


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation_dataset.json"
RESULTS_PATH = BASE_DIR / "evaluation_results.json"


def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def check_expected_sources(expected_sources, retrieved_sources):
    """
    Checks whether the expected research papers appear
    in the final selected sources.
    """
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

        found = any(
            alias in filename
            for alias in aliases
            for filename in retrieved_filenames
        )

        results[expected] = found

    return results


def check_expected_facts(expected_facts, answer):
    """
    Fact-coverage check supporting both exact strings and lists of
    equivalent phrasing alternatives (OR-groups) so reasonable paraphrasing
    does not trigger false failures while still verifying each required concept.
    """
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
            label = str(item.get("label", alternatives[0] if alternatives else ""))
        else:
            alternatives = [str(item)]
            label = str(item)

        hit = next(
            (alt for alt in alternatives if " ".join(alt.lower().split()) in answer_norm),
            None
        )
        if hit is not None:
            matched_details.append({"fact": label, "matched_phrase": hit})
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


def check_citations(answer, retrieved_sources, answerable):
    """Verify inline [n] citations fall within 1..len(retrieved_sources)."""
    cited_nums = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
    max_idx = len(retrieved_sources)
    out_of_range = sorted({n for n in cited_nums if n < 1 or n > max_idx})
    valid_citations = sorted({n for n in cited_nums if 1 <= n <= max_idx})

    if answerable:
        citation_valid = len(valid_citations) > 0 and len(out_of_range) == 0
    else:
        citation_valid = len(out_of_range) == 0

    return {
        "cited_indices": sorted(set(cited_nums)),
        "out_of_range_citations": out_of_range,
        "citation_valid": citation_valid
    }


def check_abstention(answer):
    """
    Simple heuristic to detect whether the assistant
    acknowledges missing information.
    """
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


def evaluate_question(assistant, item):
    question_id = item["id"]
    question = item["question"]

    print("\n" + "=" * 70)
    print(f"Evaluating {question_id}")
    print(f"Question: {question}")
    print("=" * 70)

    # Generate an answer using the existing RAG pipeline.
    response = assistant.answer_question(question)

    answer = response.get("answer", "")
    sources = response.get("sources", [])

    # Evaluate source coverage.
    source_checks = check_expected_sources(
        item["expected_sources"],
        sources
    )

    source_passed = all(source_checks.values())

    # Evaluate expected facts.
    fact_checks = check_expected_facts(
        item["expected_facts"],
        answer
    )

    # Evaluate abstention for unanswerable questions.
    abstained = check_abstention(answer)

    # Evaluate inline citation validity.
    citation_checks = check_citations(answer, sources, item["answerable"])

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

    if not item["answerable"]:
        print(f"\nAbstention detected: {abstained}")

    print(
        "\nEvaluation result:",
        "PASS" if source_passed and answer_check else "REVIEW"
    )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the OncoExplain RAG pipeline."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions."
    )

    args = parser.parse_args()

    dataset = load_dataset()

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be greater than zero.")

        dataset = dataset[:args.limit]

    print("\n=== OncoExplain RAG Evaluation ===")
    print(f"Questions to evaluate: {len(dataset)}")

    assistant = ResearchAssistant()

    results = []

    for item in dataset:
        try:
            result = evaluate_question(assistant, item)
            results.append(result)

        except Exception as error:
            print(f"\nERROR evaluating {item['id']}: {error}")

            results.append({
                "id": item["id"],
                "category": item["category"],
                "error": str(error),
                "evaluation_failed": True
            })

    successful_results = [
        result for result in results
        if not result.get("evaluation_failed", False)
    ]

    total = len(results)
    evaluated = len(successful_results)

    source_passes = sum(
        result["source_passed"]
        for result in successful_results
    )

    answer_passes = sum(
        result["answer_check_passed"]
        for result in successful_results
    )

    citation_passes = sum(
        result["citation_checks"]["citation_valid"]
        for result in successful_results
    )

    combined_passes = sum(
        result["source_passed"]
        and result["answer_check_passed"]
        for result in successful_results
    )

    summary = {
        "total_questions": total,
        "successfully_evaluated": evaluated,
        "evaluation_errors": total - evaluated,
        "source_passes": source_passes,
        "answer_check_passes": answer_passes,
        "citation_passes": citation_passes,
        "combined_passes": combined_passes,
        "source_pass_rate": round(source_passes / evaluated, 2)
        if evaluated else 0,
        "answer_check_pass_rate": round(answer_passes / evaluated, 2)
        if evaluated else 0,
        "combined_pass_rate": round(combined_passes / evaluated, 2)
        if evaluated else 0
    }

    output = {
        "summary": summary,
        "results": results
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nDetailed results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
