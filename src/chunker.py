
"""
Simple fixed-size text chunker for our RAG learning project.

This first implementation uses character counts so we can
understand chunking before moving to token-based strategies.
"""

from typing import Any


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict[str, Any]]:
    """
    Split extracted page text into overlapping chunks.

    Each chunk retains its source filename and page number.

    Args:
        pages: Page dictionaries returned by document_loader.
        chunk_size: Maximum number of characters in each chunk.
        overlap: Number of characters shared by consecutive chunks.

    Returns:
        A list of chunk dictionaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks = []

    for page in pages:
        text = page["text"]

        # Move forward by chunk_size - overlap characters each time.
        step = chunk_size - overlap

        for start in range(0, len(text), step):
            end = start + chunk_size

            chunk_text = text[start:end].strip()

            # Skip chunks containing only whitespace.
            if not chunk_text:
                continue

            chunks.append(
                {
                    "text": chunk_text,
                    "source": page["source"],
                    "page": page["page"],
                }
            )

    return chunks


if __name__ == "__main__":
    from src.document_loader import load_pdf

    pages = load_pdf("data/sample.pdf")

    chunks = chunk_pages(
        pages,
        chunk_size=500,
        overlap=100,
    )

    print(f"Pages loaded: {len(pages)}")
    print(f"Chunks created: {len(chunks)}")

    # Inspect the first two chunks.
    for index, chunk in enumerate(chunks[:2], start=1):
        print(f"\n--- Chunk {index} ---")
        print(f"Source: {chunk['source']}, page: {chunk['page']}")
        print(chunk["text"])
