# FastAPI RAG, Tool-Calling Agent & FastMCP Backend

A modular backend system built with **FastAPI** and the **Google GenAI SDK** (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, and `gemini-embedding-001`), combining Retrieval-Augmented Generation (RAG), dynamic tool calling, multi-step routing with fallback handling, and an independent **FastMCP** server.

## Key Features

- **PDF Ingestion & Chunking (`/upload-pdf`):** Extracts text from PDF files, splits it into overlapping chunks (`chunk_text`) to preserve context across boundaries, generates vector embeddings, and stores them in memory.
- **Semantic Retrieval & RAG (`/ask`):** Computes query embeddings, ranks chunks using cosine similarity (`cosine_similarity`), selects the top-$k$ passages (`retrieve_context`), and generates grounded answers.
- **Tool-Calling Agent (`/agent-ask`):** Dynamically invokes tools—combining PDF document retrieval with a deterministic telecommunications calculation tool (`calculate_snr_db`).
- **Multi-Step Agent with Fallback (`/multi-step-ask`):** Tracks execution state (`MultiStepState`) across routing paths (`snr`, `rag`, `general`) with automated fallback verification (`fallback_used`) when primary results are insufficient.
- **Standalone MCP Server (`mcp_server.py`):** Exposes tools and project resources (such as `info://project-overview`) via **FastMCP**, verified with a test client (`mcp_client_test.py`).

## Project Structure

```text
rag-fastapi-project/
├── main.py              # FastAPI application, RAG pipeline, and agent endpoints
├── mcp_server.py        # Independent FastMCP server exposing tools and resources
├── mcp_client_test.py   # Client script for testing MCP tools and resources
├── .env                 # Environment variables (not committed)
└── README.md