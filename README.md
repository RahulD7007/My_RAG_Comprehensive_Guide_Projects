
# RAG Comparison App: Vector-only vs. Hybrid Retrieval

A learning project that compares **vector-only RAG** and **hybrid RAG** on questions about a PDF-based knowledge source.

The project includes:
- Retrieval and answer generation using vector-only RAG
- Retrieval and answer generation using hybrid RAG
- A comparison script for evaluating both pipelines
- A FastAPI backend for serving RAG answers
- A Streamlit frontend for asking questions and inspecting retrieved evidence

## Project architecture

```text
User
 |
 v
Streamlit UI
 |
 v
FastAPI
 |
 +------------------------+
 |                        |
 v                        v
Vector-only RAG        Hybrid RAG
 |                        |
 v                        v
Retrieved chunks       Retrieved chunks
 |                        |
 v                        v
LLM answer             LLM answer
 |                        |
 +-----------+------------+
             |
             v
Answer + source chunks
             |
             v
Streamlit displays results
```

## Project structure

```text
rag_learning_project/
│
├── src/
│   ├── retriever.py
│   ├── rag_answer.py
│   ├── hybrid_rag_answer.py
│   └── api.py
│
├── tests/
│   └── rag_eval_questions.json
│
├── streamlit_app.py
├── .gitignore
├── README.md
└── requirements.txt
```

Your project may contain additional modules for document loading, chunking, embeddings, and vector-store setup.

## Requirements

- Python 3.10 or a compatible Python version
- A configured PDF ingestion and retrieval pipeline
- Required LLM credentials, if your answer-generation pipeline uses a hosted model
- FastAPI, Uvicorn, Streamlit, and Requests

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd rag_learning_project
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

If the project has a `requirements.txt` file:

```powershell
pip install -r requirements.txt
```

Otherwise, install the API and UI packages:

```powershell
pip install fastapi uvicorn streamlit requests
```

Install the remaining dependencies required by your existing RAG modules.

### 4. Configure environment variables

Create a local `.env` file if your RAG code requires API keys or other settings.

For example:

```dotenv
# Add the environment variables your own code expects.
# Do not commit real credentials.
```

Keep `.env` out of Git. If you use a hosted LLM, follow that provider's instructions for setting its API key.

## Run the application

Open two terminals in the project root and activate the virtual environment in each.

### Terminal 1: Start FastAPI

```powershell
python -m uvicorn src.api:app --reload
```

The API should be available at:

- API base URL: `http://127.0.0.1:8000`
- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

### Terminal 2: Start Streamlit

```powershell
streamlit run streamlit_app.py
```

Open the local URL Streamlit prints in the terminal, usually `http://localhost:8501`.

## API endpoints

### `GET /health`

Checks whether the API process is running.

Example response:

```json
{
  "status": "ok"
}
```

### `POST /ask`

Ask a question using one retrieval strategy.

Example request:

```json
{
  "question": "What is the purpose of splitting data into training and testing sets?",
  "retriever": "hybrid"
}
```

Supported `retriever` values:

- `vector_only`
- `hybrid`

The response contains the generated answer and retrieved source chunks, including page metadata when available.

### `POST /compare`

Runs the same question through both retrieval strategies.

Example request:

```json
{
  "question": "Compare grid search and randomized search for hyperparameter tuning."
}
```

The response contains a vector-only result and a hybrid result.

## Evaluation

The project includes a manual comparison process for evaluating answers using:

- Correctness
- Grounding
- Citation accuracy
- Retrieval relevance

The comparison script also performs a basic citation-presence check. A cited page appearing in retrieved metadata does **not** prove that the page supports the answer's specific claim; citations should be checked against the retrieved text.

Run the evaluation script from the project root:

```powershell
python -m src.compare_rag_answers
```

The evaluation questions are loaded from:

```text
tests/rag_eval_questions.json
```

## Notes and limitations

- Retrieval and answer generation depend on the project's configured document store and LLM.
- The API's returned source chunks are evidence for inspection, not an automatic guarantee of citation correctness.
- The manual evaluation scores are based on the questions tested; a small evaluation set is not sufficient to establish that one retrieval strategy is universally better.
- The app is intended as a local learning/demo project. Add authentication, request limits, production logging, and deployment configuration before exposing it publicly.

## Future improvements

- Add chat history to the Streamlit interface.
- Display source passages with more convenient citation navigation.
- Add a repeatable evaluation report for a larger question set.
- Reduce duplicate retrieval between source-chunk collection and answer generation.
- Add tests for the API endpoints and RAG response schemas.

## License

Add a license file if you intend to distribute or publish this project. Make sure the PDF, dataset, and other source materials may be shared under their applicable terms.
