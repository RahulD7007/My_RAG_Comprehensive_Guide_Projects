
"""
PDF document loader for our RAG learning project.

This module extracts text from each page of a PDF and preserves
page-level metadata for later chunking and source citations.
"""

from pathlib import Path

from pypdf import PdfReader

import re


def clean_page_text(text: str) -> str:
    """Remove known PDF footer artifacts while preserving page content."""
    cleaned_lines = []

    for line in text.splitlines():
        # Remove the recurring filename/date footer.
        if re.fullmatch(r"\s*book\.md\s+\d{4}-\d{2}-\d{2}\s*", line):
            continue

        # Remove page counters such as "12 / 366".
        if re.fullmatch(r"\s*\d+\s*/\s*\d+\s*", line):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def load_pdf(pdf_path: str | Path) -> list[dict[str, str | int]]:
    """
    Extract text from a PDF, keeping the page number with each page.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        A list of dictionaries, one for each page containing text.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the file is not a readable PDF.
    """
    path = Path(pdf_path)

    # Validate the input path before attempting to read the PDF.
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ValueError(f"Could not read PDF: {path}") from exc

    documents = []

    # PdfReader.pages is a sequence of individual PDF pages.
    for page_number, page in enumerate(reader.pages, start=1):

        # Extract text from this page.
        raw_text = page.extract_text() or ""
        text = clean_page_text(raw_text)

        # Remove leading and trailing whitespace.
        text = text.strip()

        # Keep only pages where text was successfully extracted.
        if text:
            documents.append(
                {
                    "text": text,
                    "page": page_number,
                    "source": path.name,
                }
            )

    return documents


if __name__ == "__main__":
    # This path is relative to the project root.
    pdf_file = Path("data") / "sample.pdf"

    pages = load_pdf(pdf_file)

    print(f"Extracted text from {len(pages)} pages.")

    # Display a preview of the first extracted page.
    if pages:
        print("\nFirst page preview:")
        print(pages[0]["text"][:1000])
        print(f"\nSource: {pages[0]['source']}")
        print(f"Page: {pages[0]['page']}")
    else:
        print("No selectable text was extracted from this PDF.")
