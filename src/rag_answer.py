"""
Answer questions using retrieved PDF chunks and Groq.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.retriever import retrieve


load_dotenv()

# Groq model ID used by this project.
GROQ_MODEL = "openai/gpt-oss-20b"


def build_context(chunks: list[dict]) -> str:
    """Format retrieved passages with source and page information."""
    return "\n\n".join(
        (
            f"[Passage {index} | PDF page(s): {chunk['pages']}]\n"
            f"{chunk['text']}"
        )
        for index, chunk in enumerate(chunks, start=1)
    )


def answer_question_from_chunks(
    question: str,
    chunks: list[dict],
) -> str:
    """
    Generate a grounded answer from chunks already retrieved.

    This function does not perform retrieval. The caller supplies the
    relevant chunks, whether they came from the original index or an
    uploaded PDF's dedicated Chroma collection.
    """
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Add it to your project .env file."
        )

    if not chunks:
        return "I couldn't find relevant information in the document."

    context = build_context(chunks)

    prompt = f"""
Answer the question using only the provided PDF context.
If the context does not answer the question, say so.
Cite supporting pages using [PDF p. 184] or [PDF pp. 184-185].
Do not invent facts or citations.

PDF context:
{context}

Question:
{question}
"""

    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
    )

    response = llm.invoke(prompt)
    return response.content


def answer_question(
    question: str,
    top_k: int = 4,
) -> str:
    """Retrieve from the project's original index and generate an answer."""
    chunks = retrieve(question, top_k=top_k)

    return answer_question_from_chunks(
        question=question,
        chunks=chunks,
    )


def main() -> None:
    """Try a question against the indexed PDF."""
    question = "What is the purpose of a train-test split?"

    print(f"Question: {question}\n")
    print(answer_question(question))


if __name__ == "__main__":
    main()