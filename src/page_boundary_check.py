"""Inspect neighboring PDF pages for paragraphs split across page boundaries."""

from pathlib import Path

from src.document_loader import load_pdf


def main() -> None:
    """Print page endings and following page beginnings."""
    # Build the PDF path relative to the project root.
    pdf_path = Path("data") / "sample.pdf"

    # Pass the required path to load_pdf().
    pages = load_pdf(pdf_path)

    # Inspect five consecutive boundaries: pages 11→12 through 15→16.
    for index in range(10, 15):
        current_page = pages[index]
        next_page = pages[index + 1]

        print("\n" + "=" * 70)
        print(f"Page {current_page['page']} ending:")
        print(current_page["text"][-250:])

        print(f"\nPage {next_page['page']} beginning:")
        print(next_page["text"][:250])


if __name__ == "__main__":
    main()