
"""
Collect human review scores for vector-only and hybrid RAG answers.

Run compare_rag_answers.py first and inspect its answers and evidence.
Then use this script to record a manual quality assessment.

Scores are subjective review judgments, not automatic proof of correctness.
"""

import json
from pathlib import Path
from typing import Any


# Paths are relative to the project root.
EVALUATION_FILE = Path("tests/rag_eval_questions.json")
REVIEW_RESULTS_FILE = Path("tests/rag_answer_review_results.json")

# Each criterion is scored from 0 (poor) to 2 (good).
CRITERIA = [
    "correctness",
    "grounding",
    "citation_accuracy",
    "retrieval_relevance",
]

PIPELINES = ["vector_only", "hybrid"]


def load_questions() -> list[dict[str, Any]]:
    """Load the questions used in the existing RAG evaluation."""
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {EVALUATION_FILE}\n"
            "Make sure you restored rag_eval_questions.json in tests/."
        )

    with EVALUATION_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("The evaluation file must contain a list.")

    return questions


def ask_score(criterion: str) -> int:
    """Ask the reviewer for a valid 0, 1, or 2 score."""
    while True:
        value = input(f"  {criterion} (0/1/2): ").strip()

        if value in {"0", "1", "2"}:
            return int(value)

        print("  Please enter 0, 1, or 2.")


def review_pipeline(pipeline_name: str) -> dict[str, int]:
    """Collect all criterion scores for one RAG pipeline."""
    print(f"\nReviewing: {pipeline_name}")

    scores: dict[str, int] = {}

    for criterion in CRITERIA:
        scores[criterion] = ask_score(criterion)

    return scores


def ask_notes() -> str:
    """Collect optional comments about the comparison."""
    return input("Notes (optional; press Enter to skip): ").strip()


def calculate_average(
    review_records: list[dict[str, Any]],
    pipeline_name: str,
    criterion: str,
) -> float:
    """Calculate the mean score for one pipeline and criterion."""
    scores = [
        record[pipeline_name][criterion]
        for record in review_records
    ]

    if not scores:
        return 0.0

    return sum(scores) / len(scores)


def print_summary(review_records: list[dict[str, Any]]) -> None:
    """Print average scores for vector-only and hybrid RAG."""
    print("\n" + "=" * 70)
    print("MANUAL RAG ANSWER-QUALITY SUMMARY")
    print("=" * 70)

    print(f"{'Criterion':<25} {'Vector-only':>12} {'Hybrid':>12}")
    print("-" * 52)

    for criterion in CRITERIA:
        vector_average = calculate_average(
            review_records,
            "vector_only",
            criterion,
        )
        hybrid_average = calculate_average(
            review_records,
            "hybrid",
            criterion,
        )

        print(
            f"{criterion:<25} "
            f"{vector_average:>12.2f} "
            f"{hybrid_average:>12.2f}"
        )

    # Maximum is 2 points per criterion, or 8 points total.
    vector_total = sum(
        calculate_average(review_records, "vector_only", criterion)
        for criterion in CRITERIA
    )
    hybrid_total = sum(
        calculate_average(review_records, "hybrid", criterion)
        for criterion in CRITERIA
    )

    print("-" * 52)
    print(f"{'Average total (out of 8)':<25} {vector_total:>12.2f} {hybrid_total:>12.2f}")

    print(
        "\nInterpretation: compare the scores alongside your written notes "
        "and the retrieved evidence. A higher score on only three questions "
        "is an initial signal, not proof that one approach is generally better."
    )


def main() -> None:
    """Run the manual review and save scores to a JSON file."""
    questions = load_questions()
    review_records: list[dict[str, Any]] = []

    print("Manual RAG answer review")
    print("Score each criterion from 0 (poor) to 2 (good).")
    print(
        "Use the answers and retrieved passages printed by "
        "python -m src.compare_rag_answers."
    )

    for index, item in enumerate(questions, start=1):
        question = item["question"]

        print("\n" + "=" * 70)
        print(f"Question {index}: {question}")
        print("=" * 70)

        record: dict[str, Any] = {
            "question": question,
            "expected_facts": item.get("expected_facts", []),
            "expected_pages": item.get("expected_pages", []),
        }

        for pipeline_name in PIPELINES:
            record[pipeline_name] = review_pipeline(pipeline_name)

        record["notes"] = ask_notes()
        review_records.append(record)

    REVIEW_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with REVIEW_RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(review_records, file, indent=4, ensure_ascii=False)

    print(f"\nReview scores saved to: {REVIEW_RESULTS_FILE}")
    print_summary(review_records)


if __name__ == "__main__":
    main()
