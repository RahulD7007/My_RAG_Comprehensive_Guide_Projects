
"""
Hybrid retrieval using Reciprocal Rank Fusion (RRF).

Combines rankings from:
1. Dense vector retrieval through Chroma.
2. BM25 keyword retrieval.

RRF uses rank positions, so it does not compare raw BM25 scores
with Chroma distances.
"""

from src.retriever import retrieve
from src.bm25_retriever import build_bm25_index, retrieve_bm25


# RRF constant. A larger value reduces the impact of rank differences.
RRF_K = 60


def reciprocal_rank_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    rrf_k: int = RRF_K,
) -> list[dict]:
    """
    Fuse two ranked result lists.

    Chunks are matched by their exact text. Different chunks from the
    same PDF page remain separate results.
    """
    fused: dict[str, dict] = {}

    # Process both retrieval lists. Rank starts at 1, not 0.
    for retriever_name, results in (
        ("vector", vector_results),
        ("bm25", bm25_results),
    ):
        for rank, result in enumerate(results, start=1):

            # Each retriever returns the chunk text under a different shape.
            if retriever_name == "vector":
                chunk_text = result["text"]
                metadata = {
                    "pages": result.get("pages", "unknown"),
                    "source": result.get("source", "unknown"),
                }
            else:
                chunk_text = result["text"]
                metadata = result["metadata"]

            # Exact text is our chunk identity for this initial exercise.
            if chunk_text not in fused:
                fused[chunk_text] = {
                    "text": chunk_text,
                    "metadata": metadata,
                    "rrf_score": 0.0,
                    "ranks": {},
                }

            fused[chunk_text]["rrf_score"] += 1 / (rrf_k + rank)
            fused[chunk_text]["ranks"][retriever_name] = rank

    # Highest fused score first.
    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


def main() -> None:
    question = "What is the difference between precision and recall?"

    # Retrieve top four chunks independently from each method.
    vector_results = retrieve(question, top_k=4)

    bm25, documents, metadatas = build_bm25_index()
    bm25_results = retrieve_bm25(
        question,
        bm25,
        documents,
        metadatas,
        top_k=4,
    )

    # Combine their rankings.
    hybrid_results = reciprocal_rank_fusion(
        vector_results,
        bm25_results,
    )

    print(f"\nQuestion: {question}")
    print("\nHYBRID RRF RANKING")

    for rank, result in enumerate(hybrid_results, start=1):
        pages = result["metadata"].get("pages", "unknown")
        component_ranks = result["ranks"]

        print("-" * 70)
        print(f"Hybrid rank: {rank}")
        print(f"Pages: {pages}")
        print(f"RRF score: {result['rrf_score']:.6f}")
        print(f"Vector rank: {component_ranks.get('vector', 'not in top 4')}")
        print(f"BM25 rank: {component_ranks.get('bm25', 'not in top 4')}")
        print("\nChunk preview:")
        print(result["text"][:400])


if __name__ == "__main__":
    main()
