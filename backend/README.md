# AI Personal Notes RAG Backend

## Project Overview

This is the backend for the AI Personal Notes RAG system, built to process documents (HTML, PDF), generate vector embeddings locally, and provide robust RAG (Retrieval-Augmented Generation) and learning capabilities. It uses FastAPI for the API layer and integrates with **9Router/OpenAI-compatible endpoints** for language model capabilities, keeping vector storage locally with **Qdrant**.

## Features

- **Document Parsing and Ingestion:** Support for parsing HTML and extracting text/metadata from PDF guidebooks.
- **Local Vector Database:** Uses Qdrant running in-memory or locally for storing document embeddings.
- **RAG Generation:** Answer questions based on the ingested knowledge, including full source citations.
- **Learning Tools:** Endpoint generation of multi-document summaries, multiple-choice quizzes, and interactive flashcards.
- **Retrieval Debugging:** Dedicated endpoints to view chunks and similarity scores without hitting the LLM.

## Backend Architecture

- **API Layer:** FastAPI routers for `/api/documents`, `/api/chat`, and `/api/learning`.
- **Services:** Decoupled business logic (`DocumentService`, `RagService`, `LearningService`, etc.).
- **Vector Store:** Local vector DB (Qdrant) and FastEmbed for embeddings generation.
- **LLM Integration:** 9Router setup (`openai` Python package compatible).

## Setup with `uv`

This project uses [uv](https://github.com/astral-sh/uv) for fast Python package and environment management.

1. Ensure `uv` is installed on your system.
2. Clone the repository and navigate to the `backend` directory.
3. Install dependencies by running:

```bash
uv sync
```

## Environment Variables

Copy `.env.example` to `.env` and fill in your keys. The backend connects to 9Router by default:

```env
LLM_PROVIDER=ninerouter
NINEROUTER_API_KEY=your_api_key_here
NINEROUTER_BASE_URL=http://localhost:20128/v1
NINEROUTER_MODEL=my-combo-free
LLM_TEMPERATURE=0.1
```

*(Note: Do not commit your real API keys. `.env` is excluded from version control.)*

## How to Ingest/Upload a PDF

To upload and ingest a PDF into the local Qdrant vector store, use the `/api/documents/upload` endpoint:

```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@/path/to/your/document.pdf"
```

## How to Run Tests

You can execute the test suite using `uv`:

```bash
uv run python tests/test_pdf_ingest_quick.py
uv run python tests/test_retrieval_quick.py
uv run python tests/test_rag_answer_quick.py
uv run python tests/test_learning_quick.py
```

## Evaluation

A lightweight RAG retrieval quality evaluation is implemented to assess the performance of the system against a small benchmark dataset.

To run the quick evaluation test on the sample benchmark data:

```bash
uv run python tests/test_evaluation_quick.py
```

This script will:
1. Ensure the local vector store has chunks ingested.
2. Read a sample set of questions and ground truths from `app/evaluation/benchmark_rag.csv`.
3. Retrieve relevant chunks and generate answers for each question.
4. Calculate lightweight metrics: retrieved chunk counts, citation presence rate, and average similarity score.
5. Export the detailed evaluation results to `app/evaluation/results/evaluation_results.json`.

You can modify the benchmark questions and ground truths in `app/evaluation/benchmark_rag.csv` to evaluate against your own custom dataset.

### Future RAGAS Integration (Optional)
There are placeholders in `app/evaluation/rag_evaluator.py` indicating how to integrate and run heavy metrics like `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall` using `ragas`.

## How to Run API

Start the FastAPI development server:

```bash
uv run uvicorn app.main:app --port 8000 --reload
```

## API Examples (curl)

Below are example `curl` commands to interact with the API.

### Debug Retrieval
View retrieved context for a query without calling the LLM:
```bash
curl -X POST http://localhost:8000/api/chat/debug-retrieval \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the guide?"}'
```

### Ask a Question (RAG)
Generate an answer with citations based on retrieved context:
```bash
curl -X POST http://localhost:8000/api/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of the guide?"}'
```

### Summarize
Create a summary based on relevant document chunks:
```bash
curl -X POST http://localhost:8000/api/learning/summarize \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the introductory section"}'
```

### Generate a Quiz
Generate a multi-choice quiz based on document content:
```bash
curl -X POST http://localhost:8000/api/learning/quiz \
  -H "Content-Type: application/json" \
  -d '{"query": "Generate a quiz about the main concepts", "count": 5}'
```

### Generate Flashcards
Create flashcards for learning key concepts:
```bash
curl -X POST http://localhost:8000/api/learning/flashcards \
  -H "Content-Type: application/json" \
  -d '{"query": "Key definitions", "count": 8}'
```

## Local Qdrant Storage and Data Folders

- Vector embeddings and databases are stored locally in the `data/vector_db/` (or `backend/data/vector_db/`) directories.
- Raw uploads, chunked representations, and processed files reside in `data/raw/`, `data/chunks/`, and `data/processed/`.
- **Note:** All these local data directories are ignored by Git (via `.gitignore`) to prevent accidental commits of large models, vector data, or personal files.