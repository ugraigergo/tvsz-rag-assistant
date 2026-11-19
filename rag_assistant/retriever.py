"""Two-stage retrieval: dense search in Chroma (bge-m3), then cross-encoder reranking."""
from __future__ import annotations

import logging

from .config import Settings
from .models import Hit

log = logging.getLogger(__name__)


class TwoStageRetriever:
    """Fetch ``vectorstore_k`` candidates by embedding similarity, rerank them with a cross-encoder.

    ``candidates`` and ``rerank`` are public so the evaluation harness can measure both stages
    from a single run. Heavy libraries are imported lazily in ``__init__``.
    """

    def __init__(self, settings: Settings, *, use_reranker: bool = True) -> None:
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings

        self.settings = settings
        log.info("Loading embedding model and Chroma index ...")
        embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        store = Chroma(persist_directory=str(settings.db_path), embedding_function=embeddings)
        self._base = store.as_retriever(search_kwargs={"k": settings.vectorstore_k})

        self._reranker = None
        if use_reranker:
            from sentence_transformers import CrossEncoder

            log.info("Loading reranker model ...")
            self._reranker = CrossEncoder(settings.reranker_model)

    def candidates(self, query: str) -> list[Hit]:
        """Stage 1: nearest chunks by embedding similarity, in similarity order."""
        docs = self._base.invoke(query)
        return [Hit(page=int(d.metadata.get("page", 0)) + 1, text=d.page_content) for d in docs]

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        """Stage 2: all candidates sorted by cross-encoder score (unchanged if reranking is off)."""
        if not hits or self._reranker is None:
            return list(hits)
        scores = self._reranker.predict([[query, h.text] for h in hits])
        ranked = sorted(zip(scores, hits), key=lambda pair: pair[0], reverse=True)
        return [Hit(page=h.page, text=h.text, score=float(s)) for s, h in ranked]

    def search(self, query: str) -> list[Hit]:
        return self.rerank(query, self.candidates(query))[: self.settings.rerank_top_k]
