"""Configuration. Defaults reproduce the original prototype; everything can be overridden with RAG_* variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else None


@dataclass(frozen=True)
class Settings:
    pdf_path: Path = ROOT_DIR / "resources" / "de_tvsz_20260924.pdf"
    db_path: Path = ROOT_DIR / "chroma_db"

    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-base"
    llm_model: str = "gemma2:2b"
    llm_temperature: float = 0.0

    chunk_size: int = 500
    chunk_overlap: int = 50
    vectorstore_k: int = 15  # candidates fetched from the vector store
    rerank_top_k: int = 5  # chunks passed to the LLM after reranking
    history_max_messages: int = 6
    # Experiment: re-join words split across lines before chunking. Needs `ingest --rebuild`.
    dehyphenate: bool = False

    # If set, answers are refused without calling the LLM when the best cross-encoder score is
    # below this value. Disabled by default: pick a value from `python -m evaluation.run` output.
    min_rerank_score: float | None = None

    # Needed when Ollama is not on localhost, e.g. http://ollama:11434 in docker compose.
    ollama_base_url: str | None = None

    def __post_init__(self) -> None:
        if self.chunk_size <= 0 or self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        if self.vectorstore_k <= 0 or self.rerank_top_k <= 0:
            raise ValueError("vectorstore_k and rerank_top_k must be positive")
        if self.rerank_top_k > self.vectorstore_k:
            raise ValueError("rerank_top_k cannot exceed vectorstore_k")
        if self.history_max_messages < 0:
            raise ValueError("history_max_messages cannot be negative")

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        min_score = _env("RAG_MIN_RERANK_SCORE")
        base_url = _env("RAG_OLLAMA_BASE_URL")
        return cls(
            pdf_path=Path(_env("RAG_PDF_PATH") or d.pdf_path),
            db_path=Path(_env("RAG_DB_PATH") or d.db_path),
            embedding_model=_env("RAG_EMBEDDING_MODEL") or d.embedding_model,
            reranker_model=_env("RAG_RERANKER_MODEL") or d.reranker_model,
            llm_model=_env("RAG_LLM_MODEL") or d.llm_model,
            llm_temperature=float(_env("RAG_LLM_TEMPERATURE") or d.llm_temperature),
            chunk_size=int(_env("RAG_CHUNK_SIZE") or d.chunk_size),
            chunk_overlap=int(_env("RAG_CHUNK_OVERLAP") or d.chunk_overlap),
            vectorstore_k=int(_env("RAG_VECTORSTORE_K") or d.vectorstore_k),
            rerank_top_k=int(_env("RAG_RERANK_TOP_K") or d.rerank_top_k),
            history_max_messages=int(_env("RAG_HISTORY_MAX_MESSAGES") or d.history_max_messages),
            dehyphenate=(_env("RAG_DEHYPHENATE") or "").lower() in ("1", "true", "yes"),
            min_rerank_score=float(min_score) if min_score is not None else None,
            ollama_base_url=base_url.rstrip("/") if base_url else None,
        )
