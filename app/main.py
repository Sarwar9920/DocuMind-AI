from datetime import datetime, timezone
from pathlib import Path
import re
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import Settings, settings as default_settings
from app.models import AskRequest, AskResponse, DocumentMetadata, UploadResponse
from app.services.pdf_ocr import extract_pdf_pages
from app.services.rag import RagService
from app.services.store import DocumentStore


STATIC_DIR = Path(__file__).parent / "static"


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or "document.pdf"


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    cfg = custom_settings or default_settings
    cfg.ensure_directories()

    doc_store = DocumentStore(cfg.metadata_db_path)
    rag_service = RagService(cfg)

    application = FastAPI(
        title=cfg.app_name,
        description="AI-powered PDF Document Extraction, OCR, and RAG Question-Answering API",
        version="1.0.0",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health")
    def health_check() -> dict:
        return {
            "status": "ok",
            "app_name": cfg.app_name,
            "llm_configured": bool(cfg.openai_api_key),
            "model": cfg.openai_model if cfg.openai_api_key else "extractive-fallback",
            "embedding_provider": cfg.embedding_provider,
        }

    @application.post(
        "/documents/upload",
        response_model=UploadResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files (.pdf) are supported.",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF file is empty.",
            )

        doc_id = uuid.uuid4().hex[:12]
        safe_name = _sanitize_filename(file.filename)
        stored_path = cfg.upload_dir / f"{doc_id}_{safe_name}"
        stored_path.write_bytes(raw_bytes)

        try:
            pages, native_pages, ocr_pages = extract_pdf_pages(
                stored_path,
                min_native_chars_per_page=cfg.min_native_chars_per_page,
                ocr_render_dpi=cfg.ocr_render_dpi,
            )
        except Exception as exc:
            stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Failed to parse PDF: {exc}",
            ) from exc

        num_chunks = rag_service.index_document(
            doc_id=doc_id,
            filename=safe_name,
            pages=pages,
        )
        if num_chunks == 0:
            stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No extractable text or OCR content found in the PDF.",
            )

        metadata = DocumentMetadata(
            doc_id=doc_id,
            filename=safe_name,
            num_pages=len(pages),
            native_pages=native_pages,
            ocr_pages=ocr_pages,
            num_chunks=num_chunks,
            file_size_bytes=len(raw_bytes),
            uploaded_at=datetime.now(timezone.utc).isoformat(),
        )
        doc_store.add_document(metadata)

        return UploadResponse(
            document=metadata,
            message=f"Indexed '{safe_name}' ({len(pages)} pages, {num_chunks} chunks).",
        )

    @application.get("/documents", response_model=list[DocumentMetadata])
    def list_documents() -> list[DocumentMetadata]:
        return doc_store.list_documents()

    @application.get("/documents/{doc_id}", response_model=DocumentMetadata)
    def get_document(doc_id: str) -> DocumentMetadata:
        doc = doc_store.get_document(doc_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return doc

    @application.delete("/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict:
        doc = doc_store.get_document(doc_id)
        if not doc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )

        rag_service.delete_document(doc_id)
        stored_path = cfg.upload_dir / f"{doc_id}_{doc.filename}"
        stored_path.unlink(missing_ok=True)
        doc_store.delete_document(doc_id)
        return {"deleted": True, "doc_id": doc_id}

    @application.post("/ask", response_model=AskResponse)
    def ask_question(request: AskRequest) -> AskResponse:
        try:
            return rag_service.answer_question(request)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Failed to generate answer: {exc}",
            ) from exc

    return application


app = create_app()
