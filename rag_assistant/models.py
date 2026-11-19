"""Plain data containers shared by the service, the API and the evaluation code."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Turn:
    """One message of the conversation history."""

    role: str  # "user" or "assistant"
    content: str


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk. ``page`` is 1-based and matches the page number printed in the PDF."""

    page: int
    text: str
    score: float | None = None  # cross-encoder score; None until the chunk has been reranked


@dataclass(frozen=True)
class Source:
    page: int
    score: float | None
    snippet: str


@dataclass
class Answer:
    text: str
    refused: bool
    sources: list[Source] = field(default_factory=list)
    standalone_query: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)
