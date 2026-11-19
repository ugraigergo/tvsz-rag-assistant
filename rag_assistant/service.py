"""Orchestration: rewrite -> retrieve -> (optionally refuse) -> generate. Framework-free and testable."""
from __future__ import annotations

import time
from typing import Callable, Iterator, Optional, Protocol, Sequence

from .config import Settings
from .ingest import index_exists
from .models import Answer, Hit, Source, Turn
from .text import (
    REFUSAL_TEXT,
    clean_history,
    is_refusal,
    sanitize_user_input,
    snippet,
    trim_history,
)


class Retriever(Protocol):
    def search(self, query: str) -> list[Hit]: ...


class Answerer(Protocol):
    def contextualize(self, question: str, history: Sequence[Turn]) -> str: ...

    def stream(
        self, question: str, hits: Sequence[Hit], history: Sequence[Turn]
    ) -> Iterator[str]: ...


class RagService:
    def __init__(self, retriever: Retriever, answerer: Answerer, settings: Settings) -> None:
        self.retriever = retriever
        self.answerer = answerer
        self.settings = settings

    def _below_threshold(self, hits: Sequence[Hit]) -> bool:
        threshold = self.settings.min_rerank_score
        top = hits[0].score if hits else None
        return threshold is not None and top is not None and top < threshold

    def ask(
        self,
        question: str,
        history: Optional[Sequence[Turn]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Answer:
        question = sanitize_user_input(question)
        if not question:
            raise ValueError("The question is empty.")
        history = clean_history(trim_history(history or [], self.settings.history_max_messages))

        t0 = time.perf_counter()
        standalone = self.answerer.contextualize(question, history)
        t1 = time.perf_counter()
        hits = self.retriever.search(standalone)
        t2 = time.perf_counter()
        timings = {
            "rewrite": (t1 - t0) * 1000,
            "retrieval": (t2 - t1) * 1000,
            "generation": 0.0,
        }

        # Nothing relevant found: say so instead of letting a small model improvise.
        if not hits or self._below_threshold(hits):
            if on_token:
                on_token(REFUSAL_TEXT)
            return Answer(REFUSAL_TEXT, True, [], standalone, timings)

        parts: list[str] = []
        for chunk in self.answerer.stream(question, hits, history):
            parts.append(chunk)
            if on_token:
                on_token(chunk)
        text = "".join(parts)
        timings["generation"] = (time.perf_counter() - t2) * 1000

        refused = is_refusal(text)
        sources = (
            []
            if refused
            else [Source(page=h.page, score=h.score, snippet=snippet(h.text)) for h in hits]
        )
        return Answer(text, refused, sources, standalone, timings)


def build_default_service(settings: Settings | None = None) -> RagService:
    """Wire the real retriever and Ollama answerer. Imports the heavy libraries lazily."""
    settings = settings or Settings.from_env()
    if not index_exists(settings):
        raise RuntimeError(
            f"No index at {settings.db_path}. Build it first: python -m rag_assistant.ingest"
        )
    from .chain import OllamaAnswerer
    from .retriever import TwoStageRetriever

    return RagService(TwoStageRetriever(settings), OllamaAnswerer(settings), settings)
