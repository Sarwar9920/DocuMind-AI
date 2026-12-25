from typing import Literal
from pydantic import BaseModel, Field


class PageExtraction(BaseModel):
    page_number: int
    method: Literal["native", "ocr"]
    char_count: int
    text: str


class DocumentMetadata(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    native_pages: int
    ocr_pages: int
    num_chunks: int
    file_size_bytes: int
    uploaded_at: str


class UploadResponse(BaseModel):
    document: DocumentMetadata
    message: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question about uploaded PDFs.")
    doc_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Number of chunks to retrieve.",
    )
    chat_history: list[ChatMessage] | None = Field(
        default=None,
        description="Optional prior conversation turns for context.",
    )


class SourceCitation(BaseModel):
    doc_id: str
    filename: str
    page_number: int
    extraction_method: str
    score: float | None = None
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    mode: Literal["llm", "extractive_fallback"]
    model: str
    citations: list[SourceCitation]
