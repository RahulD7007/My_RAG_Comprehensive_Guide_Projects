"""Retrieve relevant document chunks from the persistent Chroma index."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Must match the model used when indexing the document chunks.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHROMA_PATH = Path("data") / "chroma_db"
COLLECTION_NAME = "ml_book_chunks"


def retrieve(question: str, top_k: int = 4) -> list[dict]:
    """Return the top-k chunks most relevant to a user's question."""
    if not question.strip():
        raise ValueError("The question must not be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Load the same embedding model used during indexing.
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # Embed the question into the same vector space as the stored chunks.
    question_vector = embedding_model.encode(
        question,
        normalize_embeddings=True,
    )

    # Connect to the existing persistent database and collection.
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    # Ask Chroma for the nearest stored vectors.
    results = collection.query(
        query_embeddings=[question_vector.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []

    # Chroma returns nested lists because a query can contain multiple questions.
    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved_chunks.append(
            {
                "text": document,
                "source": metadata["source"],
                "pages": metadata["pages"],
                "distance": distance,
            }
        )

    return retrieved_chunks


def main() -> None:
    """Run a sample query and print retrieved passages."""
    question = "What is the difference between Grid Search and Randomized Search?"

    chunks = retrieve(question, top_k=4)

    print(f"Question: {question}")

    for rank, chunk in enumerate(chunks, start=1):
        print("\n" + "=" * 70)
        print(f"Rank: {rank}")
        print(f"Source: {chunk['source']}")
        print(f"PDF page(s): {chunk['pages']}")
        print(f"Chroma distance: {chunk['distance']:.4f}")
        print("Retrieved text:")
        print(chunk["text"])


if __name__ == "__main__":
    main()