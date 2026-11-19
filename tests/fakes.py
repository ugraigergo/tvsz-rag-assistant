"""Test doubles for the retriever and the LLM side."""
from __future__ import annotations

from rag_assistant.models import Hit


class FakeRetriever:
    def __init__(self, hits=None):
        self.hits = [Hit(43, "három alkalom", 2.5), Hit(37, "másik rész", 0.4)] if hits is None else hits
        self.queries: list[str] = []

    def search(self, query):
        self.queries.append(query)
        return list(self.hits)


class FakeAnswerer:
    def __init__(self, chunks=("Három ", "alkalom."), standalone_suffix="", error=None):
        self.chunks = chunks
        self.standalone_suffix = standalone_suffix
        self.error = error
        self.stream_calls = 0
        self.seen_question = None
        self.seen_history = None

    def contextualize(self, question, history):
        self.seen_history = list(history)
        return question + self.standalone_suffix

    def stream(self, question, hits, history):
        self.stream_calls += 1
        self.seen_question = question
        if self.error:
            raise self.error
        yield from self.chunks
