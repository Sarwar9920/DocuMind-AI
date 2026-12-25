from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def test_end_to_end_rag_flow(tmp_path: Path) -> None:
    test_settings = Settings(
        upload_dir=tmp_path / "uploads",
        vector_db_dir=tmp_path / "chroma",
        metadata_db_path=tmp_path / "documents.json",
        openai_api_key="",
        embedding_provider="local",
    )
    app = create_app(test_settings)
    client = TestClient(app)

    # 1. Health check
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # 2. Upload a 2-page PDF
    pdf_bytes = _make_pdf_bytes(
        [
            "Quarterly Financial Report: Total revenue reached 12.5 million dollars in Q4.",
            "Engineering Update: The new OCR pipeline processes scanned invoices in 200ms.",
        ]
    )
    upload_res = client.post(
        "/documents/upload",
        files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201, upload_res.text
    doc_meta = upload_res.json()["document"]
    doc_id = doc_meta["doc_id"]
    assert doc_meta["num_pages"] == 2
    assert doc_meta["native_pages"] == 2
    assert doc_meta["num_chunks"] >= 2

    # 3. List & get document
    list_res = client.get("/documents")
    assert list_res.status_code == 200
    assert len(list_res.json()) == 1

    get_res = client.get(f"/documents/{doc_id}")
    assert get_res.status_code == 200
    assert get_res.json()["filename"] == "report.pdf"

    # 4. Ask a question using RAG
    ask_res = client.post(
        "/ask",
        json={"question": "What was the total revenue in Q4?"},
    )
    assert ask_res.status_code == 200
    body = ask_res.json()
    assert "12.5 million" in body["answer"]
    assert len(body["citations"]) >= 1
    assert body["citations"][0]["doc_id"] == doc_id
    assert body["citations"][0]["filename"] == "report.pdf"

    # 5. Delete document and verify cleanup
    del_res = client.delete(f"/documents/{doc_id}")
    assert del_res.status_code == 200
    assert client.get("/documents").json() == []
