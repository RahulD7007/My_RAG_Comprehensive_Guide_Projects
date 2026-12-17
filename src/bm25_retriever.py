
"""
BM25 keyword retrieval over the PDF chunks stored in Chroma.

BM25 ranks documents using the query terms, their frequency in a chunk,
and how common those terms are across the whole collection.
"""

import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma


# Keep these settings consistent with your existing vector store.
CHROMA_PATH = Path("data/chroma_db")
COLLECTION_NAME = "ml_book_chunks"


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens for BM25."""
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())


def build_bm25_index() -> tuple[BM25Okapi, list[str], list[dict]]:
    """Load Chroma chunks and build an in-memory BM25 index."""
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
    )

    # Read the stored chunk text and metadata.
    stored_data = vector_store.get()

    documents = stored_data["documents"]
    metadatas = stored_data["metadatas"]

    if not documents:
        raise ValueError(
            "No chunks found in Chroma. Run src.vector_store first."
        )

    # BM25 needs each document represented as a list of tokens.
    tokenized_documents = [tokenize(document) for document in documents]

    bm25 = BM25Okapi(tokenized_documents)

    return bm25, documents, metadatas


def retrieve_bm25(
    question: str,
    bm25: BM25Okapi,
    documents: list[str],
    metadatas: list[dict],
    top_k: int = 4,
) -> list[dict]:
    """Return the top-k chunks ranked by BM25."""
    query_tokens = tokenize(question)

    if not query_tokens:
        raise ValueError("Question must contain searchable words.")

    scores = bm25.get_scores(query_tokens)

    # Sort chunk indices from highest BM25 score to lowest.
    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:
        results.append(
            {
                "text": documents[index],
                "metadata": metadatas[index],
                "bm25_score": float(scores[index]),
            }
        )

    return results


if __name__ == "__main__":
    bm25, documents, metadatas = build_bm25_index()

    question = "What is the difference between precision and recall?"

    results = retrieve_bm25(
        question=question,
        bm25=bm25,
        documents=documents,
        metadatas=metadatas,
        top_k=4,
    )

    print(f"\nQuestion: {question}\n")

    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]

        print("-" * 70)
        print(f"Rank: {rank}")
        print(f"Pages: {metadata.get('pages', 'unknown')}")
        print(f"BM25 score: {result['bm25_score']:.4f}")
        print("\nChunk preview:")
        print(result["text"][:500])
