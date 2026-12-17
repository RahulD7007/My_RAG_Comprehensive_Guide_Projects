"""Create recursive chunks across page boundaries with page-range metadata."""

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_loader import load_pdf


def create_continuous_chunks(pdf_path: Path) -> list[dict]:
    """Chunk joined page text and attach the pages covered by each chunk."""
    pages = load_pdf(pdf_path)

    # Track each page's character range within the joined document.
    page_ranges = []
    full_text_parts = []
    current_offset = 0

    for page in pages:
        page_text = page["text"].strip()

        if not page_text:
            continue

        # Add a newline between pages so words don't accidentally join.
        if full_text_parts:
            full_text_parts.append("\n")
            current_offset += 1

        start_offset = current_offset
        full_text_parts.append(page_text)
        current_offset += len(page_text)
        end_offset = current_offset

        page_ranges.append(
            {
                "start": start_offset,
                "end": end_offset,
                "page": page["page"],
            }
        )

    full_text = "".join(full_text_parts)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )

    split_docs = splitter.create_documents([full_text])

    chunks = []

    for doc in split_docs:
        chunk_start = doc.metadata["start_index"]
        chunk_end = chunk_start + len(doc.page_content)

        # A chunk may overlap one or more original page ranges.
        covered_pages = [
            page_range["page"]
            for page_range in page_ranges
            if chunk_start < page_range["end"]
            and chunk_end > page_range["start"]
        ]

        chunks.append(
            {
                "text": doc.page_content,
                "source": str(pdf_path),
                "pages": covered_pages,
                "start_index": chunk_start,
            }
        )

    return chunks


def main() -> None:
    """Run the chunker and show a few chunks crossing page boundaries."""
    pdf_path = Path("data") / "sample.pdf"
    chunks = create_continuous_chunks(pdf_path)

    print(f"Total continuous chunks: {len(chunks)}")

    # Display chunks whose text is associated with multiple pages.
    cross_page_chunks = [chunk for chunk in chunks if len(chunk["pages"]) > 1]

    print(f"Chunks covering multiple pages: {len(cross_page_chunks)}")

    for chunk in cross_page_chunks[:5]:
        print("\n" + "-" * 70)
        print(f"Pages: {chunk['pages']}")
        print(chunk["text"])


if __name__ == "__main__":
    main()