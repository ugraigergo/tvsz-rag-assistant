"""HTTP API: ``uvicorn rag_assistant.api:app``. Models load at startup, not at import."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .models import Turn
from .service import RagService, build_default_service

log = logging.getLogger("rag_assistant.api")


class TurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[TurnIn] = Field(default_factory=list, max_length=20)


class SourceOut(BaseModel):
    page: int
    score: Optional[float] = None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    standalone_query: str
    sources: list[SourceOut]
    timings_ms: dict[str, float]


def create_app(service: Optional[RagService] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            app.state.service = build_default_service()
        yield

    app = FastAPI(
        title="DE TVSZ RAG assistant",
        description="Answers questions about the University of Debrecen study regulations, with page sources.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.service = service  # tests inject a fake; production builds it at startup

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # Plain `def`: FastAPI runs it in a worker thread, so the blocking LLM call does not stall the event loop.
    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        svc: RagService = request.app.state.service
        history = [Turn(t.role, t.content) for t in body.history]
        try:
            answer = svc.ask(body.question, history)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception:
            log.exception("Answer generation failed")
            raise HTTPException(status_code=503, detail="The answer backend is unavailable.")
        return AskResponse(
            answer=answer.text,
            refused=answer.refused,
            standalone_query=answer.standalone_query,
            sources=[SourceOut(page=s.page, score=s.score, snippet=s.snippet) for s in answer.sources],
            timings_ms={k: round(v, 1) for k, v in answer.timings_ms.items()},
        )

    return app


app = create_app()
