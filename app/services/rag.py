from pathlib import Path
import re
from typing import Any
import unicodedata

import numpy as np
import onnxruntime as ort
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.models import AskRequest, AskResponse, ChatMessage, PageExtraction, SourceCitation


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
}


class _WordPieceTokenizer:
    """Lightweight BERT WordPiece tokenizer backed by vocab.txt."""

    def __init__(self, vocab_path: Path, max_length: int = 256) -> None:
        tokens = vocab_path.read_text(encoding="utf-8").splitlines()
        self.vocab = {tok: idx for idx, tok in enumerate(tokens)}
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.max_length = max_length

    @staticmethod
    def _strip_accents(text: str) -> str:
        return "".join(
            ch for ch in unicodedata.normalize("NFD", text)
            if unicodedata.category(ch) != "Mn"
        )

    def encode(self, text: str) -> list[int]:
        cleaned = self._strip_accents(text.lower())
        pre_tokens = re.findall(r"[a-z0-9]+|[^\s\w]", cleaned)
        ids: list[int] = [self.cls_id]

        for token in pre_tokens:
            if len(ids) >= self.max_length - 1:
                break
            if token in self.vocab:
                ids.append(self.vocab[token])
                continue

            start = 0
            sub_ids: list[int] = []
            is_bad = False
            while start < len(token):
                end = len(token)
                matched_id = None
                while start < end:
                    substr = token[start:end]
                    if start > 0:
                        substr = "##" + substr
                    if substr in self.vocab:
                        matched_id = self.vocab[substr]
                        break
                    end -= 1
                if matched_id is None:
                    is_bad = True
                    break
                sub_ids.append(matched_id)
                start = end

            if is_bad:
                ids.append(self.unk_id)
            else:
                for sid in sub_ids:
                    if len(ids) >= self.max_length - 1:
                        break
                    ids.append(sid)

        ids.append(self.sep_id)
        return ids


class LocalOnnxEmbeddings(Embeddings):
    """LangChain Embeddings using local ONNX MiniLM-L6-v2 (no API key or PyTorch needed)."""

    MAX_LENGTH = 256

    def __init__(self) -> None:
        cache_dir = Path(__file__).resolve().parents[2] / "storage" / "onnx_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_dir = cache_dir / "onnx"
        if not (model_dir / "model.onnx").exists():
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = cache_dir
            ONNXMiniLM_L6_V2()._download_model_if_not_exists()

        self._tokenizer = _WordPieceTokenizer(model_dir / "vocab.txt", max_length=self.MAX_LENGTH)
        self._session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        encoded = [self._tokenizer.encode(t) for t in texts]
        max_len = min(max(len(ids) for ids in encoded), self.MAX_LENGTH)
        batch_size = len(encoded)

        input_ids = np.zeros((batch_size, max_len), dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_len), dtype=np.int64)

        for i, ids in enumerate(encoded):
            seq_len = min(len(ids), max_len)
            input_ids[i, :seq_len] = ids[:seq_len]
            attention_mask[i, :seq_len] = 1

        outputs = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )
        token_embeddings = outputs[0]
        mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        summed = np.sum(token_embeddings * mask_expanded, axis=1)
        counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-9, a_max=None)
        normalized = pooled / norms
        return normalized.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode_batch([text])[0]


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider.lower() == "openai" and settings.openai_api_key:
        kwargs: dict[str, Any] = {
            "model": settings.openai_embedding_model,
            "api_key": settings.openai_api_key,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        return OpenAIEmbeddings(**kwargs)
    return LocalOnnxEmbeddings()


class RagService:
    """Manages document chunking, vector indexing, retrieval, and QA generation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embeddings = build_embeddings(settings)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.vector_store = Chroma(
            collection_name="pdf_documents",
            embedding_function=self.embeddings,
            persist_directory=str(settings.vector_db_dir),
        )

    def index_document(
        self,
        doc_id: str,
        filename: str,
        pages: list[PageExtraction],
    ) -> int:
        page_docs: list[Document] = []
        for page in pages:
            if not page.text.strip():
                continue
            page_docs.append(
                Document(
                    page_content=page.text,
                    metadata={
                        "doc_id": doc_id,
                        "filename": filename,
                        "page_number": page.page_number,
                        "extraction_method": page.method,
                    },
                )
            )

        if not page_docs:
            return 0

        chunks = self.splitter.split_documents(page_docs)
        ids: list[str] = []
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx
            ids.append(f"{doc_id}_chunk_{idx}")

        self.vector_store.add_documents(documents=chunks, ids=ids)
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        self.vector_store._collection.delete(where={"doc_id": doc_id})

    def retrieve(
        self,
        question: str,
        doc_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[tuple[Document, float]]:
        total = self.vector_store._collection.count()
        if total == 0:
            return []

        k = min(top_k or self.settings.top_k, total)
        chroma_filter: dict[str, Any] | None = None
        if doc_ids:
            if len(doc_ids) == 1:
                chroma_filter = {"doc_id": doc_ids[0]}
            else:
                chroma_filter = {"doc_id": {"$in": doc_ids}}

        results = self.vector_store.similarity_search_with_relevance_scores(
            query=question,
            k=k,
            filter=chroma_filter,
        )
        return results

    def answer_question(self, request: AskRequest) -> AskResponse:
        retrieved = self.retrieve(
            question=request.question,
            doc_ids=request.doc_ids,
            top_k=request.top_k,
        )

        if not retrieved:
            return AskResponse(
                answer=(
                    "No matching document context was found. "
                    "Please upload a PDF document first or broaden your document filter."
                ),
                mode="llm" if self.settings.openai_api_key else "extractive_fallback",
                model=self.settings.openai_model if self.settings.openai_api_key else "extractive-fallback",
                citations=[],
            )

        citations = [
            SourceCitation(
                doc_id=str(doc.metadata.get("doc_id", "")),
                filename=str(doc.metadata.get("filename", "unknown.pdf")),
                page_number=int(doc.metadata.get("page_number", 1)),
                extraction_method=str(doc.metadata.get("extraction_method", "native")),
                score=round(float(score), 4),
                excerpt=doc.page_content[:320].strip(),
            )
            for doc, score in retrieved
        ]

        if self.settings.openai_api_key:
            answer = self._generate_llm_answer(
                question=request.question,
                retrieved=retrieved,
                chat_history=request.chat_history,
            )
            return AskResponse(
                answer=answer,
                mode="llm",
                model=self.settings.openai_model,
                citations=citations,
            )

        answer = self._generate_extractive_answer(
            question=request.question,
            retrieved=retrieved,
        )
        return AskResponse(
            answer=answer,
            mode="extractive_fallback",
            model="extractive-fallback",
            citations=citations,
        )

    def _generate_llm_answer(
        self,
        question: str,
        retrieved: list[tuple[Document, float]],
        chat_history: list[ChatMessage] | None = None,
    ) -> str:
        context_blocks = []
        for idx, (doc, score) in enumerate(retrieved, start=1):
            filename = doc.metadata.get("filename", "unknown.pdf")
            page_num = doc.metadata.get("page_number", "?")
            method = doc.metadata.get("extraction_method", "native")
            context_blocks.append(
                f"[{idx}] Source: {filename} (Page {page_num}, {method}, score={score:.2f})\n"
                f"{doc.page_content}"
            )
        context_text = "\n\n---\n\n".join(context_blocks)

        history_messages = []
        for msg in (chat_history or [])[-8:]:
            if msg.role == "user":
                history_messages.append(HumanMessage(content=msg.content))
            else:
                history_messages.append(AIMessage(content=msg.content))

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a precise document intelligence assistant. Answer the user's "
                    "question using ONLY the provided PDF context below. Cite sources inline "
                    "using [filename, p.X]. If the context does not contain enough information "
                    "to answer, clearly state what is missing.\n\nContext:\n{context}",
                ),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{question}"),
            ]
        )

        llm_kwargs: dict[str, Any] = {
            "model": self.settings.openai_model,
            "temperature": self.settings.llm_temperature,
            "api_key": self.settings.openai_api_key,
        }
        if self.settings.openai_base_url:
            llm_kwargs["base_url"] = self.settings.openai_base_url

        llm = ChatOpenAI(**llm_kwargs)
        chain = prompt | llm | StrOutputParser()
        return chain.invoke(
            {
                "context": context_text,
                "history": history_messages,
                "question": question,
            }
        ).strip()

    def _generate_extractive_answer(
        self,
        question: str,
        retrieved: list[tuple[Document, float]],
    ) -> str:
        query_terms = {
            tok for tok in re.findall(r"[a-z0-9]+", question.lower())
            if tok not in _STOPWORDS and len(tok) > 1
        }

        scored_sentences: list[tuple[int, float, str, str, int]] = []
        for doc, rel_score in retrieved:
            filename = str(doc.metadata.get("filename", "unknown.pdf"))
            page_num = int(doc.metadata.get("page_number", 1))
            sentences = re.split(r"(?<=[.!?])\s+|\n+", doc.page_content.strip())
            for sent in sentences:
                clean = sent.strip()
                if len(clean) < 15:
                    continue
                sent_terms = set(re.findall(r"[a-z0-9]+", clean.lower()))
                overlap = len(query_terms & sent_terms)
                scored_sentences.append((overlap, float(rel_score), clean, filename, page_num))

        scored_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top_sentences = scored_sentences[:4]

        if not top_sentences:
            first_doc, _ = retrieved[0]
            fname = first_doc.metadata.get("filename", "unknown.pdf")
            pnum = first_doc.metadata.get("page_number", 1)
            return f"Relevant excerpt [{fname}, p.{pnum}]: {first_doc.page_content[:400].strip()}"

        bullets = [
            f"- {sent} [{fname}, p.{pnum}]"
            for _, _, sent, fname, pnum in top_sentences
        ]
        return (
            "Based on the retrieved document sections (extractive mode — set OPENAI_API_KEY "
            "for full LLM synthesis):\n" + "\n".join(bullets)
        )
