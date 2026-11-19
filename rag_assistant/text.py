"""Small pure helpers. No heavy imports here so they can be unit-tested without any model."""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from .models import Turn

REFUSAL_TEXT = "Nem tudom a dokumentum alapján."

# Phrases the prompt asks the model to use when it declines. Matching on phrases is a heuristic:
# it is also what the original prototype did. See "Known limitations" in the README.
REFUSAL_PHRASES = (
    "nem tudom a dokumentum alapján",
    "csak a tvsz-szel kapcsolatos",
    "utasítsd el",
)

# Delimiters used by the prompt templates. A user must not be able to close or reopen them.
_DELIMITER_TAGS = re.compile(r"</?\s*(user_input|context)\s*>", re.IGNORECASE)


def is_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def sanitize_user_input(text: str) -> str:
    """Remove the prompt delimiter tags from user-supplied text and trim whitespace."""
    return _DELIMITER_TAGS.sub("", text).strip()


def trim_history(history: Sequence[Turn], max_messages: int) -> list[Turn]:
    """Keep only the most recent ``max_messages`` messages."""
    if max_messages <= 0:
        return []
    return list(history)[-max_messages:]


def clean_history(history: Iterable[Turn]) -> list[Turn]:
    """Sanitize user turns; assistant turns are model output and are passed through."""
    return [
        Turn(t.role, sanitize_user_input(t.content) if t.role == "user" else t.content)
        for t in history
    ]


def unique_pages(pages: Iterable[int]) -> list[int]:
    return sorted(set(pages))


def format_source_line(pages: Iterable[int]) -> str:
    return "[Forrás: TVSZ " + ", ".join(str(p) for p in unique_pages(pages)) + ". oldal(ak)]"


_HYPHEN_BREAK = re.compile(r"(?<=\w)-[ \t]*\n[ \t]*(?=[a-zà-ű])")


def dehyphenate(text: str) -> str:
    """Re-join words that were split by a hyphen at the end of a line ("engedé-\nlyével" -> "engedélyével").

    Also joins genuine compounds that happen to break at their hyphen ("záróvizsga-\nbizottság"),
    which is why it is an opt-in experiment (RAG_DEHYPHENATE=1) and not the default.
    """
    return _HYPHEN_BREAK.sub("", text)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def snippet(text: str, limit: int = 200) -> str:
    flat = normalize_ws(text)
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"
