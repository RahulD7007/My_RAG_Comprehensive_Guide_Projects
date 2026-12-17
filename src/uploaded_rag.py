"""
Index uploaded PDFs in separate Chroma collections and retrieve their chunks.

Each uploaded PDF receives a unique document ID and collection. This keeps
uploaded-document chunks isolated from the project's original knowledge base.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import chromadb
from sentence_transformers import SentenceTransformer

from src.continuous_chunker import create_continuous_chunks
from src.rag_answer import answer_question_from_chunks


# Use the same embedding model as the existing vector store.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Reuse the project's persistent Chroma database directory.
CHROMA_PATH = Path("data") / "chroma_db"

# Each uploaded PDF gets a separate Chroma collection.
UPLOAD_COLLECTION_PREFIX = "upload_"


def get_embedding_model() -> SentenceTransformer:
    """Load the embedding model used for uploaded-document indexing."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_chroma_client() -> chromadb.PersistentClient:
    """Connect to the project's persistent Chroma database."""
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def index_uploaded_pdf(
    file_bytes: bytes,
    filename: str,
) -> tuple[str, int]:
    """
    Chunk, embed, and index an uploaded PDF in its own Chroma collection.

    Args:
        file_bytes: Raw bytes received from the upload endpoint.
        filename: Original uploaded filename.

    Returns:
        A tuple of (document_id, indexed_chunk_count).

    Raises:
        ValueError: If the uploaded PDF is empty or produces no text chunks.
    """
    if not file_bytes:
        raise ValueError("The uploaded PDF is empty.")

    # Create an ID unique to this upload.
    document_id = uuid4().hex
    collection_name = f"{UPLOAD_COLLECTION_PREFIX}{document_id}"

    # The existing chunker accepts a filesystem path.
    # Write the upload temporarily, then pass that path to the chunker.
    with TemporaryDirectory() as temporary_directory:
        temporary_pdf_path = Path(temporary_directory) / "uploaded.pdf"
        temporary_pdf_path.write_bytes(file_bytes)

        chunks = create_continuous_chunks(temporary_pdf_path)

    if not chunks:
        raise ValueError(
            "No text chunks were extracted from the PDF. "
            "It may be scanned or contain no selectable text."
        )

    # Embed all chunks using the same model as the existing vector index.
    embedding_model = get_embedding_model()
    texts = [chunk["text"] for chunk in chunks]

    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Create a collection dedicated to this uploaded PDF.
    client = get_chroma_client()
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Chroma metadata values must be scalar values.
    metadatas = [
        {
            "source": filename,
            "pages": ",".join(str(page) for page in chunk["pages"]),
            "start_index": int(chunk["start_index"]),
            "document_id": document_id,
        }
        for chunk in chunks
    ]

    # Chunk IDs need only be unique within this collection.
    chunk_ids = [
        f"chunk-{index:05d}"
        for index in range(len(chunks))
    ]

    collection.add(
        ids=chunk_ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=vectors.tolist(),
    )

    return document_id, collection.count()


def retrieve_uploaded_chunks(
    document_id: str,
    question: str,
    top_k: int = 4,
) -> list[dict[str, str | int | float]]:
    """
    Retrieve relevant chunks from one uploaded PDF's Chroma collection.

    Args:
        document_id: ID returned by index_uploaded_pdf().
        question: User's question.
        top_k: Maximum number of chunks to retrieve.

    Returns:
        Retrieved chunks with text, source filename, pages, and distance.

    Raises:
        ValueError: If the question or document ID is invalid.
    """
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    collection_name = f"{UPLOAD_COLLECTION_PREFIX}{document_id}"
    client = get_chroma_client()

    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise ValueError(
            f"No indexed uploaded PDF found for document ID: {document_id}"
        ) from exc

    # Avoid asking Chroma for results from an empty collection.
    chunk_count = collection.count()

    if chunk_count == 0:
        return []

    # Query embeddings must use the same embedding model as indexed chunks.
    embedding_model = get_embedding_model()
    query_vector = embedding_model.encode(
        question,
        normalize_embeddings=True,
    )

    result = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=min(top_k, chunk_count),
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks = []

    # Chroma groups results by query. We submitted one question.
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    for text, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):
        retrieved_chunks.append(
            {
                "text": text,
                "source": metadata["source"],
                "pages": metadata["pages"],
                "distance": float(distance),
            }
        )

    return retrieved_chunks


def answer_uploaded_pdf(
    document_id: str,
    question: str,
    retriever: str = "vector_only",
    top_k: int = 4,
) -> dict:
    """
    Retrieve evidence from an uploaded PDF and generate a grounded answer.

    Uploaded PDFs currently support vector-only retrieval.

    Returns:
        A dictionary with an answer string and source-chunk dictionaries.
    """
    if retriever != "vector_only":
        raise ValueError(
            "Uploaded PDFs currently support vector_only retrieval."
        )

    chunks = retrieve_uploaded_chunks(
        document_id=document_id,
        question=question,
        top_k=top_k,
    )

    answer = answer_question_from_chunks(
        question=question,
        chunks=chunks,
    )

    return {
        "answer": answer,
        "sources": [
            {
                "pages": chunk["pages"],
                "text": chunk["text"],
            }
            for chunk in chunks
        ],
    }