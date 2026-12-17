"""
FastAPI application for PDF RAG.

Endpoints:
    GET  /health
    POST /upload
    POST /ask
    POST /compare

Questions without a document_id use the existing knowledge base.
Questions with a document_id use that uploaded PDF's dedicated index.
"""

import logging
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.retriever import retrieve
from src.rag_answer import answer_question
from src.hybrid_rag_answer import (
    get_hybrid_context,
    answer_hybrid_question,
)
from src.uploaded_rag import (
    index_uploaded_pdf,
    answer_uploaded_pdf,
)


# ---------- Application configuration ----------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TOP_K = 4
PREVIEW_LENGTH = 1000
MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB

app = FastAPI(
    title="RAG Comparison API",
    description=(
        "Compare vector-only and hybrid RAG, "
        "including questions about uploaded PDFs."
    ),
    version="1.1.0",
)


# ---------- API schemas ----------

class AskRequest(BaseModel):
    """Request body for a single RAG query."""

    question: str = Field(min_length=1, max_length=2000)
    retriever: Literal["vector_only", "hybrid"] = "vector_only"
    document_id: str | None = None


class CompareRequest(BaseModel):
    """Request body for comparing both RAG approaches."""

    question: str = Field(min_length=1, max_length=2000)
    document_id: str | None = None


class SourceChunk(BaseModel):
    """Retrieved chunk returned as evidence."""

    pages: str
    text: str


class RAGResult(BaseModel):
    """Answer and retrieved evidence from one RAG pipeline."""

    retriever: str
    answer: str
    sources: list[SourceChunk]


class CompareResponse(BaseModel):
    """Side-by-side results from both retrieval strategies."""

    question: str
    vector_only: RAGResult
    hybrid: RAGResult


class UploadResponse(BaseModel):
    """Metadata returned after indexing an uploaded PDF."""

    document_id: str
    filename: str
    chunk_count: int


# ---------- Convert retrieved chunks to API-friendly data ----------

def get_chunk_text(chunk: Any) -> str:
    """Extract text from a string, dictionary, or LangChain Document."""

    if isinstance(chunk, str):
        return chunk

    if isinstance(chunk, dict):
        for key in ("text", "page_content", "content", "document"):
            value = chunk.get(key)
            if isinstance(value, str):
                return value

    page_content = getattr(chunk, "page_content", None)

    if isinstance(page_content, str):
        return page_content

    return str(chunk)


def get_chunk_pages(chunk: Any) -> str:
    """Extract page metadata from a retrieved chunk."""

    if isinstance(chunk, dict):
        pages = chunk.get("pages")

        if pages is not None:
            return str(pages)

        metadata = chunk.get("metadata", {})

        if isinstance(metadata, dict):
            pages = metadata.get("pages")

            if pages is not None:
                return str(pages)

            page = metadata.get("page")

            if page is not None:
                return str(page)

    metadata = getattr(chunk, "metadata", None)

    if isinstance(metadata, dict):
        pages = metadata.get("pages", metadata.get("page"))

        if pages is not None:
            return str(pages)

    return "page metadata unavailable"


def make_sources(chunks: list[Any]) -> list[SourceChunk]:
    """Convert retrieved chunks into API response models."""

    sources = []

    for chunk in chunks:
        text = get_chunk_text(chunk).strip()

        # Limit evidence text returned to the frontend.
        if len(text) > PREVIEW_LENGTH:
            text = text[:PREVIEW_LENGTH] + "..."

        sources.append(
            SourceChunk(
                pages=get_chunk_pages(chunk),
                text=text,
            )
        )

    return sources


# ---------- Run existing RAG pipelines ----------

def run_vector_rag(question: str) -> RAGResult:
    """Run vector-only RAG against the original knowledge base."""

    # Retrieve once for the evidence displayed to the user.
    chunks = retrieve(question, top_k=TOP_K)

    # Existing answer_question() performs its own retrieval.
    answer = answer_question(question, top_k=TOP_K)

    return RAGResult(
        retriever="vector_only",
        answer=str(answer),
        sources=make_sources(chunks),
    )


def run_hybrid_rag(question: str) -> RAGResult:
    """Run hybrid RAG against the original knowledge base."""

    chunks = get_hybrid_context(question, top_k=TOP_K)
    answer = answer_hybrid_question(question, top_k=TOP_K)

    return RAGResult(
        retriever="hybrid",
        answer=str(answer),
        sources=make_sources(chunks),
    )


# ---------- Run RAG against an uploaded PDF ----------

def run_uploaded_rag(
    question: str,
    document_id: str,
    retriever_type: Literal["vector_only", "hybrid"],
) -> RAGResult:
    """
    Run RAG against the index belonging to one uploaded PDF.

    Uploaded PDFs currently support vector-only retrieval.
    """

    if retriever_type != "vector_only":
        raise HTTPException(
            status_code=501,
            detail=(
                "Hybrid retrieval for uploaded PDFs is not implemented yet. "
                "Choose vector_only, or use the original knowledge base "
                "for hybrid retrieval."
            ),
        )

    # answer_uploaded_pdf() returns a dictionary containing answer and sources.
    result = answer_uploaded_pdf(
        document_id=document_id,
        question=question,
        retriever=retriever_type,
        top_k=TOP_K,
    )

    return RAGResult(
        retriever=retriever_type,
        answer=str(result["answer"]),
        sources=make_sources(result["sources"]),
    )


# ---------- Endpoints ----------

@app.get("/health")
def health_check() -> dict[str, str]:
    """Report that the API process is available."""

    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
) -> UploadResponse:
    """
    Upload and index a PDF.

    Returns a document ID that the frontend supplies with later /ask requests.
    """

    filename = file.filename or "uploaded.pdf"

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    try:
        # Read at most one byte beyond the limit to detect oversized files.
        file_bytes = await file.read(MAX_PDF_SIZE_BYTES + 1)

        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        if len(file_bytes) > MAX_PDF_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds the 20 MB upload limit.",
            )

        # Basic check for the PDF file signature.
        if not file_bytes.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file does not appear to be a valid PDF.",
            )

        # index_uploaded_pdf returns (document_id, chunk_count).
        document_id, chunk_count = index_uploaded_pdf(
            file_bytes=file_bytes,
            filename=filename,
        )

        return UploadResponse(
            document_id=document_id,
            filename=filename,
            chunk_count=chunk_count,
        )

    except HTTPException:
        raise

    except ValueError as exc:
        # For example, the PDF may contain no extractable text.
        logger.warning("Uploaded PDF could not be indexed: %s", exc)

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("PDF upload/indexing failed")

        raise HTTPException(
            status_code=500,
            detail="The PDF could not be indexed.",
        ) from exc

    finally:
        await file.close()


@app.post("/ask", response_model=RAGResult)
def ask(request: AskRequest) -> RAGResult:
    """Answer a question using the selected RAG strategy."""

    try:
        # If a document ID is supplied, use that uploaded PDF's index.
        if request.document_id:
            return run_uploaded_rag(
                question=request.question,
                document_id=request.document_id,
                retriever_type=request.retriever,
            )

        # Otherwise, use the original project knowledge base.
        if request.retriever == "vector_only":
            return run_vector_rag(request.question)

        return run_hybrid_rag(request.question)

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("RAG request failed")

        raise HTTPException(
            status_code=500,
            detail="The RAG pipeline failed to process the question.",
        ) from exc


@app.post("/compare", response_model=CompareResponse)
def compare(request: CompareRequest) -> CompareResponse:
    """Compare vector-only and hybrid RAG on the original knowledge base."""

    try:
        # Uploaded PDF comparison is not implemented because its hybrid
        # retrieval pipeline has not been added yet.
        if request.document_id:
            raise HTTPException(
                status_code=501,
                detail=(
                    "Compare-both mode for uploaded PDFs is not available yet. "
                    "Use Vector-only mode to ask questions about an upload."
                ),
            )

        vector_result = run_vector_rag(request.question)
        hybrid_result = run_hybrid_rag(request.question)

        return CompareResponse(
            question=request.question,
            vector_only=vector_result,
            hybrid=hybrid_result,
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("RAG comparison failed")

        raise HTTPException(
            status_code=500,
            detail="The RAG comparison could not be completed.",
        ) from exc
    