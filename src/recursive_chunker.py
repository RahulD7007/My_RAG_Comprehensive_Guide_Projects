
"""
Recursive chunking for our RAG learning project.

This module splits PDF page text using natural text boundaries
where possible and retains source metadata for every chunk.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_loader import load_pdf


def recursive_chunk_pages(
    pages: list[dict[str, str | int]],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[dict[str, str | int]]:
    """
    Recursively split page text into overlapping chunks.

    Args:
        pages: Page dictionaries returned by load_pdf().
        chunk_size: Target maximum chunk length in characters.
        chunk_overlap: Target overlap between consecutive chunks.

    Returns:
        Chunk dictionaries containing text, source, and page.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len,
        add_start_index=True,
    )

    chunks = []

    for page in pages:
        # Split the text from this page using natural boundaries.
        page_chunks = splitter.create_documents(
            texts=[str(page["text"])],
            metadatas=[
                {
                    "source": str(page["source"]),
                    "page": int(page["page"]),
                }
            ],
        )

        for document in page_chunks:
            chunks.append(
                {
                    "text": document.page_content,
                    "source": document.metadata["source"],
                    "page": document.metadata["page"],
                    "start_index": document.metadata["start_index"],
                }
            )

    return chunks


if __name__ == "__main__":
    pages = load_pdf("data/sample.pdf")

    chunks = recursive_chunk_pages(
        pages,
        chunk_size=500,
        chunk_overlap=100,
    )

    print(f"Pages loaded: {len(pages)}")
    print(f"Recursive chunks created: {len(chunks)}")

    for index, chunk in enumerate(chunks[:2], start=1):
        print(f"\n--- Chunk {index} ---")
        print(f"Source: {chunk['source']}, page: {chunk['page']}")
        print(f"Start character: {chunk['start_index']}")
        print(chunk["text"])
