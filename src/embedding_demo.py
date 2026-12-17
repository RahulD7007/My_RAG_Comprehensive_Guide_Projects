"""Explore text embeddings and semantic similarity."""

import numpy as np
from sentence_transformers import SentenceTransformer


def main() -> None:
    """Embed sample sentences and compare their vector similarity."""
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    # Load a compact sentence embedding model.
    # The first run may download model files.
    model = SentenceTransformer(model_name)

    sentences = [
        "Classification models can be evaluated using precision and recall.",
        "Precision and recall are metrics for evaluating classifiers.",
        "A house has a kitchen, bedrooms, and a living room.",
    ]

    # Convert each sentence into a numerical vector.
    embeddings = model.encode(
        sentences,
        normalize_embeddings=True,
    )

    print(f"Number of sentences: {len(sentences)}")
    print(f"Embedding shape: {embeddings.shape}")

    # With normalized vectors, the dot product gives cosine similarity.
    similarity_01 = float(np.dot(embeddings[0], embeddings[1]))
    similarity_02 = float(np.dot(embeddings[0], embeddings[2]))

    print(f"\nSimilarity: sentence 1 vs 2 = {similarity_01:.4f}")
    print(f"Similarity: sentence 1 vs 3 = {similarity_02:.4f}")


if __name__ == "__main__":
    main()