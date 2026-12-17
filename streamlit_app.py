"""
Streamlit frontend for the RAG comparison API.

Supports:
- Uploading a PDF
- Vector-only and hybrid retrieval
- Side-by-side comparison
- Conversation history
- Displaying retrieved evidence
"""

import requests
import streamlit as st


# FastAPI address. Change this if your backend runs elsewhere.
API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 180


st.set_page_config(
    page_title="RAG Comparison",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Answer Comparison")
st.caption("Compare vector-only retrieval with hybrid retrieval.")


# ---------- Initialize session state ----------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "document_id" not in st.session_state:
    st.session_state.document_id = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# ---------- PDF upload ----------

st.subheader("Upload a PDF")

uploaded_pdf = st.file_uploader(
    "Choose a PDF to use as your knowledge source",
    type=["pdf"],
    key="pdf_uploader",
)

upload_col, status_col = st.columns([1, 3])

with upload_col:
    upload_button = st.button(
        "Upload and index PDF",
        type="secondary",
        disabled=uploaded_pdf is None,
    )

with status_col:
    if st.session_state.document_name:
        st.success(
            f"Active document: {st.session_state.document_name}"
        )
    else:
        st.caption(
            "No uploaded PDF selected. The backend's existing knowledge "
            "base will be used."
        )


def post_to_api(endpoint: str, payload: dict) -> dict:
    """Send a JSON POST request to the FastAPI backend."""

    response = requests.post(
        f"{API_BASE_URL}{endpoint}",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()
    return response.json()


def display_result(result: dict) -> None:
    """Display an answer and its retrieved source chunks."""

    st.markdown(result.get("answer", "No answer returned."))

    sources = result.get("sources", [])

    with st.expander(f"Retrieved evidence ({len(sources)} chunks)"):
        if not sources:
            st.info("No source chunks were returned.")
            return

        for index, source in enumerate(sources, start=1):
            pages = source.get("pages", "Page metadata unavailable")
            text = source.get("text", "")

            st.markdown(f"**Chunk {index} · PDF page(s): {pages}**")
            st.write(text)

            if index < len(sources):
                st.divider()


# ---------- Upload selected PDF to FastAPI ----------

if upload_button and uploaded_pdf is not None:
    try:
        with st.spinner("Uploading PDF and creating its search index..."):
            response = requests.post(
                f"{API_BASE_URL}/upload",
                files={
                    "file": (
                        uploaded_pdf.name,
                        uploaded_pdf.getvalue(),
                        "application/pdf",
                    )
                },
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()
            upload_result = response.json()

        st.session_state.document_id = upload_result["document_id"]
        st.session_state.document_name = upload_result.get(
            "filename",
            uploaded_pdf.name,
        )

        # Clear previous conversation because it may refer to another PDF.
        st.session_state.chat_history = []

        st.success(
            f"PDF indexed successfully: {st.session_state.document_name}"
        )

    except requests.exceptions.ConnectionError:
        st.error(
            "Could not connect to FastAPI. "
            "Make sure the backend is running."
        )

    except requests.exceptions.Timeout:
        st.error("PDF indexing timed out. Try a smaller PDF.")

    except requests.exceptions.HTTPError as error:
        st.error(f"FastAPI returned an error: {error}")

    except (KeyError, ValueError) as error:
        st.error(f"Unexpected upload response: {error}")


# ---------- Original question input and retrieval selector ----------

question = st.text_area(
    "Enter your question",
    placeholder=(
        "Compare grid search and randomized search "
        "for hyperparameter tuning."
    ),
    height=100,
)

mode = st.radio(
    "Choose retrieval mode",
    options=["Vector-only", "Hybrid", "Compare both"],
    horizontal=True,
)

submit_col, clear_col = st.columns([1, 1])

with submit_col:
    submit = st.button(
        "Get answer",
        type="primary",
        disabled=not question.strip(),
    )

with clear_col:
    clear_chat = st.button("Clear chat")


if clear_chat:
    st.session_state.chat_history = []
    st.rerun()


# ---------- Ask the RAG backend ----------

if submit:
    st.session_state.chat_history.append(
        {
            "role": "user",
            "question": question,
        }
    )

    # Include the uploaded document ID when one has been indexed.
    document_payload = {
        "document_id": st.session_state.document_id,
    }

    try:
        with st.spinner("Retrieving evidence and generating answer..."):

            if mode == "Vector-only":
                result = post_to_api(
                    "/ask",
                    {
                        "question": question,
                        "retriever": "vector_only",
                        **document_payload,
                    },
                )

                assistant_message = {
                    "role": "assistant",
                    "mode": mode,
                    "result": result,
                }

            elif mode == "Hybrid":
                result = post_to_api(
                    "/ask",
                    {
                        "question": question,
                        "retriever": "hybrid",
                        **document_payload,
                    },
                )

                assistant_message = {
                    "role": "assistant",
                    "mode": mode,
                    "result": result,
                }

            else:
                result = post_to_api(
                    "/compare",
                    {
                        "question": question,
                        **document_payload,
                    },
                )

                assistant_message = {
                    "role": "assistant",
                    "mode": mode,
                    "vector_only": result["vector_only"],
                    "hybrid": result["hybrid"],
                }

        st.session_state.chat_history.append(assistant_message)

    except requests.exceptions.ConnectionError:
        st.error(
            "Could not connect to FastAPI. "
            "Make sure the backend is running."
        )

    except requests.exceptions.Timeout:
        st.error("The RAG request timed out. Try again.")

    except requests.exceptions.HTTPError as error:
        st.error(f"FastAPI returned an error: {error}")

    except (KeyError, ValueError) as error:
        st.error(f"The API returned an unexpected response: {error}")


# ---------- Display conversation history ----------

if st.session_state.chat_history:
    st.divider()
    st.header("Conversation")

    for message in st.session_state.chat_history:

        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["question"])

        elif message["role"] == "assistant":
            with st.chat_message("assistant"):

                if message["mode"] == "Compare both":
                    left, right = st.columns(2)

                    with left:
                        st.subheader("Vector-only")
                        display_result(message["vector_only"])

                    with right:
                        st.subheader("Hybrid")
                        display_result(message["hybrid"])

                elif message["mode"] == "Vector-only":
                    st.subheader("Vector-only answer")
                    display_result(message["result"])

                else:
                    st.subheader("Hybrid answer")
                    display_result(message["result"])