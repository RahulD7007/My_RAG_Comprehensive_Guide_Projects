
"""
Analyze the size and basic quality of our generated RAG chunks.
"""

from statistics import mean

from src.document_loader import load_pdf
from src.recursive_chunker import recursive_chunk_pages

import re


def analyze_chunks(chunks: list[dict]) -> None:
    """Print useful statistics about a collection of chunks."""

    if not chunks:
        print("No chunks to analyze.")
        return

    # Measure the character length of each chunk.
    lengths = [len(chunk["text"]) for chunk in chunks]

    print(f"Total chunks: {len(chunks)}")
    print(f"Shortest chunk: {min(lengths)} characters")
    print(f"Longest chunk: {max(lengths)} characters")
    print(f"Average chunk length: {mean(lengths):.1f} characters")

    # Identify chunks that are unusually short.
    short_chunks = [
        chunk for chunk in chunks
        if len(chunk["text"]) < 100
    ]

    print(f"Chunks shorter than 100 characters: {len(short_chunks)}")

    # Display the shortest examples for manual inspection.
    for chunk in short_chunks[:3]:
        print("\n--- Short chunk ---")
        print(f"Page: {chunk['page']}")
        print(chunk["text"])


if __name__ == "__main__":
    pages = load_pdf("data/sample.pdf")

    chunks = recursive_chunk_pages(
        pages,
        chunk_size=500,
        chunk_overlap=100,
    )

    analyze_chunks(chunks)


# Verify that the known footer patterns were removed from extracted pages.
footer_hits = [
    (page["page"], line)
    for page in pages
    for line in page["text"].splitlines()
    if "book.md 2026-09-23" in line or re.fullmatch(r"\s*\d+\s*/\s*366\s*", line)
]

print(f"Known footer lines still present: {len(footer_hits)}")
print(footer_hits[:5])