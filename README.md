# DocuMind AI

An AI-powered system that accepts PDF documents (both native text and scanned/image-based PDFs), extracts information using PyMuPDF + RapidOCR, indexes document context in ChromaDB via LangChain, and answers user questions with source citations through a FastAPI backend and built-in web UI.

## Tech Stack
- **Python 3.12+**
- **FastAPI** + **Uvicorn** (REST API + interactive Swagger UI at `/docs` + web UI at `/`)
- **PyMuPDF (`fitz`)** + **RapidOCR (`rapidocr-onnxruntime`)** (hybrid native text + OCR extraction per page)
- **LangChain** (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-openai`)
- **ChromaDB** (persistent vector store with built-in ONNX `all-MiniLM-L6-v2` local embeddings or OpenAI embeddings)

## Quick Start

1. **Create & activate virtual environment**
   ```powershell
   cd pdf-rag-system
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment (optional)**
   ```powershell
   copy .env.example .env
   ```
   - Set `OPENAI_API_KEY` in `.env` (and optionally `OPENAI_BASE_URL` for Groq, OpenRouter, Ollama, etc.) to enable full LLM answer synthesis.
   - If `OPENAI_API_KEY` is left empty, the system runs in **extractive fallback** mode using local ONNX embeddings and Chroma retrieval so you can test the full pipeline offline/without API keys.

3. **Run the FastAPI server**
   ```powershell
   uvicorn app.main:app --reload --port 8000
   ```
   - Web UI: `http://localhost:8000/`
   - Swagger API Docs: `http://localhost:8000/docs`

4. **Run tests**
   ```powershell
   pytest -v
   ```

## API Endpoints
- `GET /health` — Service and model status
- `POST /documents/upload` — Upload a PDF, extract native/OCR text per page, chunk, and index
- `GET /documents` — List all indexed PDFs
- `GET /documents/{doc_id}` — Get metadata for a specific PDF
- `DELETE /documents/{doc_id}` — Remove PDF and its vector chunks
- `POST /ask` — Ask a question (`question`, optional `doc_ids`, `top_k`, `chat_history`) and receive an answer with page-level citations
