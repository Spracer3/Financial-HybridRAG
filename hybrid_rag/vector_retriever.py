from __future__ import annotations

import json
import os
from typing import Any

# Force HuggingFace to load from local cache — prevents ReadTimeoutError on
# restricted / slow networks. The model is already downloaded from previous runs.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from .schemas import RetrievalResult


class VectorRetriever:
    def __init__(self, vector_store: Chroma, k: int = 4) -> None:
        self.vector_store = vector_store
        self.k = k

    @classmethod
    def from_persisted_store(
        cls,
        persist_directory: str = "db/chroma_db",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        k: int = 4,
    ) -> "VectorRetriever":
        embedding_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model,
            collection_metadata={"hnsw:space": "cosine"},
        )
        return cls(vector_store=vector_store, k=k)

    def retrieve(self, query: str, k: int | None = None, doc_filter: str | None = None) -> list[RetrievalResult]:
        search_k = k or self.k
        search_kwargs = {"k": search_k}
        if doc_filter:
            search_kwargs["filter"] = {"source": doc_filter}
        retriever = self.vector_store.as_retriever(search_kwargs=search_kwargs)
        documents = retriever.invoke(query)
        return self._normalize_documents(documents)


    def _normalize_documents(self, documents: list[Document]) -> list[RetrievalResult]:
        total = max(len(documents), 1)
        results: list[RetrievalResult] = []

        for index, document in enumerate(documents, start=1):
            original_data = self._parse_original_content(document.metadata)
            raw_text = original_data.get("raw_text", document.page_content)
            page = (
                original_data.get("page")
                or document.metadata.get("page")
                or document.metadata.get("page_number")
            )
            title = original_data.get("title") or self._title_from_text(raw_text)
            source_id = str(document.metadata.get("id") or f"vector-{index}")
            confidence = max(0.15, 1.0 - ((index - 1) / total) * 0.35)

            results.append(
                RetrievalResult(
                    retrieval_mode="vector",
                    source_id=source_id,
                    source_title=title,
                    page=page,
                    text=raw_text,
                    citation=self._format_citation(title, page),
                    confidence=round(confidence, 3),
                    metadata={
                        "page_content": document.page_content,
                        "tables_html": original_data.get("tables_html", []),
                        "images_base64": original_data.get("images_base64", []),
                    },
                )
            )

        return results

    @staticmethod
    def _parse_original_content(metadata: dict[str, Any]) -> dict[str, Any]:
        payload = metadata.get("original_content")
        if not payload:
            return {}
        if isinstance(payload, dict):
            return payload
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def _title_from_text(text: str) -> str:
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        return first_line[:120] if first_line else "Vector Retrieved Chunk"

    @staticmethod
    def _format_citation(title: str, page: int | str | None) -> str:
        return f"({title}, p.{page})" if page not in (None, "") else f"({title})"

