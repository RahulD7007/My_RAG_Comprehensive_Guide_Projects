
"""
Generate grounded answers using hybrid RRF retrieval.

The current vector-only answer function remains unchanged, so we can
compare vector-only and hybrid RAG side by side.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.retriever import retrieve
from src.bm25_retriever import build_bm25_index, retrieve_bm25
from src.hybrid_retriever import reciprocal_rank_fusion


# Load environment variables from the project's .env file.
load_dotenv()

RRF_TOP_K = 4


def get_hybrid_context(question: str, top_k: int = RRF_TOP_K) -> list[dict]:
    """Retrieve and fuse dense-vector and BM25 results."""
    # Dense-vector retrieval.
    vector_results = retrieve(question, top_k=4)

    # BM25 keyword retrieval.
    bm25, documents, metadatas = build_bm25_index()

    keyword_results = retrieve_bm25(
        question=question,
        bm25=bm25,
        documents=documents,
        metadatas=metadatas,
        top_k=4,
    )

    # Fuse both rankings and retain the highest-ranked chunks.
    fused_results = reciprocal_rank_fusion(
        vector_results,
        keyword_results,
    )

    return fused_results[:top_k]


def answer_hybrid_question(question: str, top_k: int = RRF_TOP_K) -> str:
    """Answer a question using only the hybrid-retrieved PDF context."""
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Check your project's .env file."
        )

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

    retrieved_chunks = get_hybrid_context(question, top_k=top_k)

    if not retrieved_chunks:
        return "I could not find relevant information in the PDF."

    # Include page metadata with each chunk so the model can cite sources.
    context_parts = []

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        pages = chunk["metadata"].get("pages", "unknown")

        context_parts.append(
            f"[Context {rank} | PDF pages {pages}]\n"
            f"{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a helpful assistant answering questions using a provided PDF.

Rules:
- Answer using only information supported by the context.
- If the context does not contain enough evidence, say so.
- Cite the page or pages that support each important claim.
- Use citations in this format: [PDF p. 177] or [PDF pp. 177-178].
- The page numbers are supplied in each context heading.
- Do not invent page numbers or cite pages absent from the context.
- Explain the answer clearly and directly.

Question:
{question}

Retrieved context:
{context}

Answer:
"""

    llm = ChatGroq(
        model=model_name,
        temperature=0,
        api_key=api_key,
    )

    response = llm.invoke(prompt)

    return response.content


if __name__ == "__main__":
    test_question = "What is the difference between precision and recall?"

    answer = answer_hybrid_question(test_question)

    print("\nHYBRID RAG ANSWER")
    print("=" * 70)
    print(answer)
