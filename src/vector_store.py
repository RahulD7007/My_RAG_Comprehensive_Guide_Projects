"""Embed document chunks and persist them in a local Chroma collection."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.continuous_chunker import create_continuous_chunks


# Keep the embedding model consistent between indexing and later querying.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Chroma will persist its database files here.
CHROMA_PATH = Path("data") / "chroma_db"

# Collection name: think of a collection as a named group of indexed chunks.
COLLECTION_NAME = "ml_book_chunks"


def main() -> None:
    """Build the local vector index from the PDF's continuous chunks."""
    pdf_path = Path("data") / "sample.pdf"

    # 1. Load chunks from the PDF.
    chunks = create_continuous_chunks(pdf_path)
    print(f"Chunks to index: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks were created. Check the PDF and chunker.")

    # 2. Load the same embedding model used in our previous experiment.
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # 3. Convert chunk text into vectors.
    texts = [chunk["text"] for chunk in chunks]

    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    print(f"Embedding matrix shape: {vectors.shape}")

    # 4. Open/create a persistent local Chroma database.
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # This lesson rebuilds the collection from scratch on each run.
    # It deletes ONLY this named collection, not the entire Chroma database.
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        # The collection may not exist on the first run.
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Chroma metadata values must be simple scalar types.
    # Store page numbers as a comma-separated string, e.g. "2,3".
    metadatas = [
        {
            "source": chunk["source"],
            "pages": ",".join(str(page) for page in chunk["pages"]),
            "start_index": int(chunk["start_index"]),
        }
        for chunk in chunks
    ]

    # Stable IDs let us identify individual chunks in the collection.
    chunk_ids = [f"chunk-{index:05d}" for index in range(len(chunks))]

    # 5. Save each chunk's ID, original text, metadata, and embedding.
    collection.add(
        ids=chunk_ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=vectors.tolist(),
    )

    print(f"Chunks stored in Chroma: {collection.count()}")
    print(f"Persistent database path: {CHROMA_PATH.resolve()}")

    # Inspect one stored record to understand what Chroma keeps.
    sample = collection.get(
        ids=["chunk-00000"],
        include=["documents", "metadatas"],
    )

    print("\nSample stored record:")
    print(f"ID: {sample['ids'][0]}")
    print(f"Metadata: {sample['metadatas'][0]}")
    print(f"Text preview: {sample['documents'][0][:300]}")


if __name__ == "__main__":
    main()