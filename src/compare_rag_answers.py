
"""
Compare vector-only RAG and hybrid RAG answers.

For every question in the RAG evaluation dataset, this script:
1. Retrieves evidence using vector-only and hybrid retrieval.
2. Generates an answer from each pipeline.
3. Prints the answers and retrieved evidence side by side.
4. Checks whether cited PDF pages appear in the retrieved context.

Citation presence is only a basic check. It does not prove that a cited
passage actually supports the claim made in the answer.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.retriever import retrieve
from src.rag_answer import answer_question
from src.hybrid_rag_answer import (
    get_hybrid_context,
    answer_hybrid_question,
)


# Keep the comparison consistent: both pipelines use the same top-k.
TOP_K = 4

# Limit evidence previews so the console output stays readable.
PREVIEW_LENGTH = 500

EVALUATION_FILE = Path("tests/rag_eval_questions.json")


def get_chunk_text(chunk: Any) -> str:
    """Extract text from common chunk/result formats."""
    if isinstance(chunk, str):
        return chunk

    if isinstance(chunk, dict):
        for key in ("text", "page_content", "content", "document"):
            value = chunk.get(key)
            if isinstance(value, str):
                return value

    # Support LangChain Document-like objects.
    page_content = getattr(chunk, "page_content", None)
    if isinstance(page_content, str):
        return page_content

    return str(chunk)


def get_chunk_pages(chunk: Any) -> str:
    """Extract page metadata from a retrieval result when available."""
    if isinstance(chunk, dict):
        # Some results store page metadata directly.
        pages = chunk.get("pages")
        if pages is not None:
            return str(pages)

        # Others store metadata inside a nested dictionary.
        metadata = chunk.get("metadata", {})
        if isinstance(metadata, dict):
            pages = metadata.get("pages")
            if pages is not None:
                return str(pages)

            page = metadata.get("page")
            if page is not None:
                return str(page)

    metadata = getattr(chunk, "metadata", None)
    if isinstance(metadata, dict):
        pages = metadata.get("pages", metadata.get("page"))
        if pages is not None:
            return str(pages)

    return "page metadata unavailable"


def parse_page_numbers(page_value: str) -> set[int]:
    """
    Convert page metadata such as '177,178' or '177-178' into page numbers.

    This is used for a simple citation-presence check, not semantic validation.
    """
    page_numbers: set[int] = set()

    # Find individual numbers and ranges.
    for start, end in re.findall(r"(\d+)\s*-\s*(\d+)", page_value):
        first_page = int(start)
        last_page = int(end)

        if first_page <= last_page:
            page_numbers.update(range(first_page, last_page + 1))

    # Remove ranges before looking for standalone numbers.
    remaining_text = re.sub(r"\d+\s*-\s*\d+", " ", page_value)

    for number in re.findall(r"\d+", remaining_text):
        page_numbers.add(int(number))

    return page_numbers


def extract_cited_pages(answer: str) -> set[int]:
    """Extract PDF page numbers from common citation formats."""
    # Normalize narrow spaces and Unicode dashes (e.g., 8‑9 -> 8-9).
    answer = unicodedata.normalize("NFKC", answer)
    answer = answer.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")

    page_groups = []

    # Examples: [PDF p. 184], [PDF pp. 8-9], [PDF pages 184,185]
    pdf_pattern = r"PDF\s+p{1,2}\.?\s*(?:pages?\s*)?([\d,\s-]+)"
    page_groups.extend(re.findall(pdf_pattern, answer, flags=re.IGNORECASE))

    # Examples: Context 1 (pages 197-198), Context 4 | PDF pages 184,185
    context_pattern = (
        r"Context\s+\d+\s*(?:\|\s*PDF\s+)?"
        r"\(?\s*pages?\s+([\d,\s-]+)\)?"
    )
    page_groups.extend(re.findall(context_pattern, answer, flags=re.IGNORECASE))

    cited_pages = set()

    for group in page_groups:
        for item in group.split(","):
            item = item.strip()

            if not item:
                continue

            if "-" in item:
                start, end = map(int, item.split("-", maxsplit=1))
                cited_pages.update(range(start, end + 1))
            else:
                cited_pages.add(int(item))

    return cited_pages


def print_evidence(label: str, chunks: list[Any]) -> set[int]:
    """Print retrieved chunks and return the set of their page numbers."""
    print(f"\n{label}")
    print("-" * len(label))

    retrieved_pages: set[int] = set()

    if not chunks:
        print("No chunks returned.")
        return retrieved_pages

    for rank, chunk in enumerate(chunks, start=1):
        pages = get_chunk_pages(chunk)
        retrieved_pages.update(parse_page_numbers(pages))

        text = get_chunk_text(chunk).replace("\n", " ").strip()
        if len(text) > PREVIEW_LENGTH:
            text = text[:PREVIEW_LENGTH] + "..."

        print(f"\nRank {rank} | Pages: {pages}")
        print(text)

    return retrieved_pages


def print_citation_check(answer: str, retrieved_pages: set[int]) -> None:
    """Flag citations whose page numbers are not present in retrieved metadata."""
    cited_pages = extract_cited_pages(answer)

    print("\nCitation presence check")
    print("----------------------")
    print(f"Cited pages:     {sorted(cited_pages)}")
    print(f"Retrieved pages: {sorted(retrieved_pages)}")

    unsupported_by_retrieval = cited_pages - retrieved_pages

    if not cited_pages:
        print("No citations matching the expected [PDF p. ...] format were found.")
    elif unsupported_by_retrieval:
        print(
            "Warning: these cited pages were not found in the retrieved "
            f"chunk metadata: {sorted(unsupported_by_retrieval)}"
        )
    else:
        print("All cited page numbers appear in the retrieved page metadata.")

    print(
        "Reminder: a citation can point to a retrieved page and still fail "
        "to support the specific claim."
    )


def load_evaluation_questions() -> list[dict[str, Any]]:
    """Load the existing evaluation dataset."""
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {EVALUATION_FILE}. "
            "Run this script from the project root directory."
        )

    with EVALUATION_FILE.open("r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list):
        raise ValueError("The evaluation JSON must contain a list of questions.")

    return questions


def main() -> None:
    """Run vector-only and hybrid RAG comparisons for the evaluation set."""
    evaluation_questions = load_evaluation_questions()

    for index, item in enumerate(evaluation_questions, start=1):
        question = item["question"]

        print("\n" + "=" * 80)
        print(f"QUESTION {index}: {question}")
        print("=" * 80)

        # Print the expected evidence from the evaluation dataset, if present.
        expected_facts = item.get("expected_facts", [])
        expected_pages = item.get("expected_pages", [])

        if expected_facts:
            print("\nExpected facts to check:")
            for fact in expected_facts:
                print(f"- {fact}")

        if expected_pages:
            print(f"\nExpected PDF pages: {expected_pages}")

        # ---------------------------------------------------------------
        # 1. Vector-only retrieval and answer
        # ---------------------------------------------------------------
        vector_chunks = retrieve(question, top_k=TOP_K)
        vector_pages = print_evidence(
            "VECTOR-ONLY RETRIEVED EVIDENCE",
            vector_chunks,
        )

        vector_answer = answer_question(question, top_k=TOP_K)

        print("\nVECTOR-ONLY ANSWER")
        print("-----------------")
        print(vector_answer)

        print_citation_check(vector_answer, vector_pages)

        # ---------------------------------------------------------------
        # 2. Hybrid retrieval and answer
        # ---------------------------------------------------------------
        hybrid_chunks = get_hybrid_context(question, top_k=TOP_K)
        hybrid_pages = print_evidence(
            "HYBRID RETRIEVED EVIDENCE",
            hybrid_chunks,
        )

        hybrid_answer = answer_hybrid_question(question, top_k=TOP_K)

        print("\nHYBRID RAG ANSWER")
        print("----------------")
        print(hybrid_answer)

        print_citation_check(hybrid_answer, hybrid_pages)

        # ---------------------------------------------------------------
        # 3. Manual comparison checklist
        # ---------------------------------------------------------------
        print("\nMANUAL REVIEW")
        print("-------------")
        print("For each answer, check:")
        print("1. Are the expected facts correctly answered?")
        print("2. Does each cited page support the nearby claim?")
        print("3. Did the answer add any fact not found in the PDF context?")
        print("4. Which retrieved chunks were useful, irrelevant, or redundant?")


if __name__ == "__main__":
    main()
