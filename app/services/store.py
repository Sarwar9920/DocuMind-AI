import json
from pathlib import Path
from threading import Lock
from app.models import DocumentMetadata


class DocumentStore:
    """Thread-safe JSON persistence for uploaded document metadata."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.db_path.exists():
            self._write_raw([])

    def _read_raw(self) -> list[dict]:
        with self._lock:
            if not self.db_path.exists():
                return []
            content = self.db_path.read_text(encoding="utf-8").strip()
            if not content:
                return []
            return json.loads(content)

    def _write_raw(self, records: list[dict]) -> None:
        with self._lock:
            self.db_path.write_text(
                json.dumps(records, indent=2),
                encoding="utf-8",
            )

    def list_documents(self) -> list[DocumentMetadata]:
        return [DocumentMetadata(**item) for item in self._read_raw()]

    def get_document(self, doc_id: str) -> DocumentMetadata | None:
        for item in self._read_raw():
            if item.get("doc_id") == doc_id:
                return DocumentMetadata(**item)
        return None

    def add_document(self, doc: DocumentMetadata) -> None:
        records = self._read_raw()
        records = [r for r in records if r.get("doc_id") != doc.doc_id]
        records.append(doc.model_dump())
        self._write_raw(records)

    def delete_document(self, doc_id: str) -> bool:
        records = self._read_raw()
        filtered = [r for r in records if r.get("doc_id") != doc_id]
        if len(filtered) == len(records):
            return False
        self._write_raw(filtered)
        return True
