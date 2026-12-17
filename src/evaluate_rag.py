"""Evaluate RAG retrieval relevance, page coverage, and generated answers."""

import json
from pathlib import Path

from src.rag_answer import answer_question
from src.retriever import retrieve


TOP_K = 4


def load_evaluation_questions(file_path: Path) -> list[dict]:
    """Load questions and expected evidence from a JSON file."""
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return data["questions"]


def parse_pages(page_metadata: str) -> set[int]:
    """Convert page metadata such as '35,36' into integer page numbers."""
    return {
        int(page.strip())
        for page in page_metadata.split(",")
        if page.strip()
    }


def ask_relevance_label(rank: int) -> bool:
    """Ask the user to label a retrieved chunk as relevant or not."""
    while True:
        label = input(
            f"Is chunk Rank {rank} relevant to the question? (y/n): "
        ).strip().lower()

        if label == "y":
            return True

        if label == "n":
            return False

        print("Please enter 'y' for relevant or 'n' for not relevant.")


def main() -> None:
    """Run the evaluation and report retrieval metrics."""
    project_root = Path(__file__).resolve().parent.parent
    json_path = project_root / "tests" / "rag_eval_questions.json"

    questions = load_evaluation_questions(json_path)

    print(f"Loaded {len(questions)} evaluation questions.")

    total_expected_pages = 0
    total_matched_pages = 0
    precision_at_k_scores = []

    for item in questions:
        question_id = item["id"]
        question = item["question"]
        expected_pages = set(item["expected_pages"])

        print("\n" + "=" * 70)
        print(f"Test {question_id}: {question}")
        print("=" * 70)

        # Retrieve the top-k chunks for this question.
        chunks = retrieve(question, top_k=TOP_K)

        # Gather page numbers represented in the retrieved chunks.
        retrieved_pages = set()
        for chunk in chunks:
            retrieved_pages.update(parse_pages(chunk["pages"]))

        # Calculate expected-page coverage.
        matched_pages = expected_pages & retrieved_pages

        total_expected_pages += len(expected_pages)
        total_matched_pages += len(matched_pages)

        page_coverage = (
            len(matched_pages) / len(expected_pages)
            if expected_pages
            else 0.0
        )

        print(f"\nExpected pages:  {sorted(expected_pages)}")
        print(f"Retrieved pages: {sorted(retrieved_pages)}")
        print(f"Matched pages:   {sorted(matched_pages)}")
        print(
            f"Expected-page coverage: "
            f"{len(matched_pages)}/{len(expected_pages)} "
            f"({page_coverage:.1%})"
        )

        # Manually judge relevance of each retrieved chunk.
        relevant_count = 0

        for rank, chunk in enumerate(chunks, start=1):
            print("\n" + "-" * 70)
            print(f"Retrieved chunk Rank {rank}")
            print(f"Pages: {chunk['pages']}")
            print(f"Chroma distance: {chunk['distance']:.4f}")

            # Show a preview to help you decide whether it answers the question.
            preview = chunk["text"][:500]
            if len(chunk["text"]) > 500:
                preview += " ..."

            print("\nChunk text preview:")
            print(preview)

            is_relevant = ask_relevance_label(rank)

            if is_relevant:
                relevant_count += 1

        # Precision@4: relevant chunks among the top 4, divided by 4.
        # If fewer than 4 chunks are returned, missing ranks count as not relevant.
        precision_at_k = relevant_count / TOP_K
        precision_at_k_scores.append(precision_at_k)

        print("\nRetrieval relevance result:")
        print(f"Relevant chunks: {relevant_count}/{TOP_K}")
        print(f"Precision@{TOP_K}: {precision_at_k:.1%}")

        # Generate the answer using the existing RAG pipeline.
        # This function performs retrieval again internally.
        answer = answer_question(question)

        print("\nGenerated answer:")
        print(answer)

        print("\nExpected facts—review manually:")
        for fact in item["expected_facts"]:
            print(f"- {fact}")

    # Calculate overall evaluation metrics.
    overall_page_coverage = (
        total_matched_pages / total_expected_pages
        if total_expected_pages
        else 0.0
    )

    mean_precision_at_k = (
        sum(precision_at_k_scores) / len(precision_at_k_scores)
        if precision_at_k_scores
        else 0.0
    )

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(
        f"Expected pages retrieved: "
        f"{total_matched_pages}/{total_expected_pages}"
    )
    print(f"Overall expected-page coverage: {overall_page_coverage:.1%}")
    print(f"Mean Precision@{TOP_K}: {mean_precision_at_k:.1%}")


if __name__ == "__main__":
    main()