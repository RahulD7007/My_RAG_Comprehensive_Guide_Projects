
"""
Evaluate hybrid retrieval with RRF against expected PDF pages.

This measures expected-page coverage for the top four fused chunks.
It does not, by itself, prove answer correctness or citation quality.
"""

import json
from pathlib import Path

from src.retriever import retrieve
from src.bm25_retriever import build_bm25_index, retrieve_bm25
from src.hybrid_retriever import reciprocal_rank_fusion


EVAL_PATH = Path("tests/rag_eval_questions.json")
TOP_K_PER_RETRIEVER = 4
HYBRID_TOP_K = 4


def parse_pages(page_value: str | None) -> set[int]:
    """Convert a comma-separated page string into a set of integers."""
    if not page_value:
        return set()

    pages = set()

    for part in str(page_value).split(","):
        part = part.strip()

        if part.isdigit():
            pages.add(int(part))

    return pages


def main() -> None:
    """Run hybrid retrieval for each evaluation question."""
    with EVAL_PATH.open("r", encoding="utf-8") as file:
        evaluation_data = json.load(file)

    questions = evaluation_data["questions"]

    # Build BM25 once, then reuse it for every question.
    bm25, documents, metadatas = build_bm25_index()

    total_expected_pages = 0
    total_matched_pages = 0

    for test in questions:
        question = test["question"]
        expected_pages = set(test["expected_pages"])

        # Retrieve independently with both methods.
        vector_results = retrieve(question, top_k=TOP_K_PER_RETRIEVER)

        keyword_results = retrieve_bm25(
            question,
            bm25,
            documents,
            metadatas,
            top_k=TOP_K_PER_RETRIEVER,
        )

        # Fuse rankings, then keep only the top four chunks for evaluation.
        fused_results = reciprocal_rank_fusion(
            vector_results,
            keyword_results,
        )
        hybrid_top_results = fused_results[:HYBRID_TOP_K]

        retrieved_pages = set()

        for result in hybrid_top_results:
            retrieved_pages.update(
                parse_pages(result["metadata"].get("pages"))
            )

        matched_pages = expected_pages.intersection(retrieved_pages)

        total_expected_pages += len(expected_pages)
        total_matched_pages += len(matched_pages)

        print("\n" + "=" * 70)
        print(f"Question: {question}")
        print(f"Expected pages: {sorted(expected_pages)}")
        print(f"Hybrid top-{HYBRID_TOP_K} pages: {sorted(retrieved_pages)}")
        print(f"Matched expected pages: {sorted(matched_pages)}")
        print(
            "Expected-page coverage: "
            f"{len(matched_pages)}/{len(expected_pages)}"
        )

        for rank, result in enumerate(hybrid_top_results, start=1):
            print(
                f"Rank {rank}: "
                f"pages={result['metadata'].get('pages', 'unknown')}, "
                f"RRF={result['rrf_score']:.6f}"
            )

    coverage = (
        total_matched_pages / total_expected_pages
        if total_expected_pages
        else 0.0
    )

    print("\n" + "=" * 70)
    print("HYBRID EVALUATION SUMMARY")
    print("=" * 70)
    print(
        f"Expected pages retrieved: "
        f"{total_matched_pages}/{total_expected_pages}"
    )
    print(f"Expected-page coverage: {coverage:.1%}")


if __name__ == "__main__":
    main()
