
"""Compare BM25 and dense-vector retrieval for one query."""

from src.retriever import retrieve
from src.bm25_retriever import build_bm25_index, retrieve_bm25


def main() -> None:
    question = "What is the difference between precision and recall?"

    # Dense-vector results from your existing Chroma retriever.
    vector_results = retrieve(question, top_k=4)

    print("\nDENSE VECTOR TOP 4")
    for rank, result in enumerate(vector_results, start=1):
        print(
            f"{rank}. pages={result['pages']}, "
            f"distance={result['distance']:.4f}"
        )

    # BM25 keyword results.
    bm25, documents, metadatas = build_bm25_index()
    keyword_results = retrieve_bm25(
        question,
        bm25,
        documents,
        metadatas,
        top_k=4,
    )

    print("\nBM25 TOP 4")
    for rank, result in enumerate(keyword_results, start=1):
        print(
            f"{rank}. pages={result['metadata'].get('pages', 'unknown')}, "
            f"score={result['bm25_score']:.4f}"
        )


if __name__ == "__main__":
    main()
