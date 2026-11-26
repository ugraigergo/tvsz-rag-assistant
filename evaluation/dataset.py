"""Labelled question set and its consistency checks.

Each answerable question carries ``gold_pages`` (1-based PDF pages that contain the answer) and
``evidence``: short verbatim snippets from those pages. ``python -m evaluation.dataset`` checks
every snippet against the PDF text, so a label can never silently drift from the document.
Without the PDF (it is not part of the repository) only the structure of the set is checked.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.config import Settings

DEFAULT_QUESTIONS = Path(__file__).resolve().parent / "questions.jsonl"
CATEGORIES = {"general", "faculty_informatics", "colloquial", "out_of_scope", "prompt_injection"}

# The PDF holds the general rules (pp. 5-64) followed by one annex per faculty, and the faculty annexes
# repeat many rules almost word for word. A question is only answered correctly from its own scope:
# the general part, or the Faculty of Informatics annex.
SCOPES: dict[str, tuple[int, int]] = {
    "general": (5, 64),
    "colloquial": (5, 64),
    "faculty_informatics": (247, 260),
}


def scope_of(category: str) -> tuple[int, int] | None:
    return SCOPES.get(category)


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    question: str
    gold_pages: tuple[int, ...] = ()
    evidence: tuple[str, ...] = ()
    answer_keywords: tuple[str, ...] = ()  # any-of, case-insensitive; a coarse end-to-end signal
    expect_refusal: bool = False

    @property
    def answerable(self) -> bool:
        return not self.expect_refusal


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[Question]:
    questions = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            questions.append(
                Question(
                    id=raw["id"],
                    category=raw["category"],
                    question=raw["question"],
                    gold_pages=tuple(raw.get("gold_pages", ())),
                    evidence=tuple(raw.get("evidence", ())),
                    answer_keywords=tuple(raw.get("answer_keywords", ())),
                    expect_refusal=bool(raw.get("expect_refusal", False)),
                )
            )
    return questions


def validate_structure(questions: list[Question], page_count: int | None = None) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for q in questions:
        if q.id in seen:
            errors.append(f"{q.id}: duplicate id")
        seen.add(q.id)
        if q.category not in CATEGORIES:
            errors.append(f"{q.id}: unknown category {q.category!r}")
        if not q.question.strip():
            errors.append(f"{q.id}: empty question")
        scope = scope_of(q.category)
        if q.answerable and scope is None:
            errors.append(f"{q.id}: category {q.category!r} has no page scope")
        if q.expect_refusal:
            if q.gold_pages or q.evidence:
                errors.append(f"{q.id}: refusal questions must not have gold pages or evidence")
        else:
            if not q.gold_pages:
                errors.append(f"{q.id}: answerable question needs gold_pages")
            if not q.evidence:
                errors.append(f"{q.id}: answerable question needs evidence snippets")
            if not q.answer_keywords:
                errors.append(f"{q.id}: answerable question needs answer_keywords")
        for p in q.gold_pages:
            if p < 1 or (page_count is not None and p > page_count):
                errors.append(f"{q.id}: gold page {p} out of range")
            elif scope is not None and not scope[0] <= p <= scope[1]:
                errors.append(f"{q.id}: gold page {p} is outside the scope {scope} of {q.category!r}")
    return errors


def normalize(text: str) -> str:
    """Collapse whitespace and re-join words the PDF split across lines ("engedé- lyével")."""
    flat = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"(?<=\w)- (?=[a-zà-ű])", "", flat)


def page_texts(pdf_path: Path) -> dict[int, str]:
    """Whitespace-normalised text per 1-based page. Needs ``pypdf`` (imported lazily)."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return {i: normalize(p.extract_text() or "") for i, p in enumerate(reader.pages, start=1)}


def pages_containing(snippet: str, texts: dict[int, str]) -> list[int]:
    needle = normalize(snippet)
    return [page for page, text in texts.items() if needle in text]


def verify_evidence(questions: list[Question], texts: dict[int, str]) -> list[str]:
    """Every snippet must occur on a gold page, and on no in-scope page that is missing from gold."""
    errors: list[str] = []
    for q in questions:
        if not q.answerable:
            continue
        gold = set(q.gold_pages)
        lo, hi = scope_of(q.category) or (1, max(texts))
        for snippet in q.evidence:
            found = {p for p in pages_containing(snippet, texts) if lo <= p <= hi}
            if not found:
                errors.append(f"{q.id}: snippet not found in pages {lo}-{hi}: {snippet!r}")
            elif not (found & gold):
                errors.append(f"{q.id}: snippet {snippet!r} is on pages {sorted(found)}, gold is {sorted(gold)}")
            elif found - gold:
                errors.append(
                    f"{q.id}: snippet {snippet!r} also occurs on in-scope pages {sorted(found - gold)}; add them to gold_pages"
                )
    return errors


def ambiguous_elsewhere(questions: list[Question], texts: dict[int, str]) -> dict[str, list[int]]:
    """Answerable questions whose evidence also appears outside their scope (e.g. in another faculty's annex)."""
    result: dict[str, list[int]] = {}
    for q in questions:
        if not q.answerable:
            continue
        lo, hi = scope_of(q.category) or (1, max(texts))
        outside = sorted({p for s in q.evidence for p in pages_containing(s, texts) if not lo <= p <= hi})
        if outside:
            result[q.id] = outside
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the question set against the PDF.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--pdf", type=Path, default=Settings().pdf_path)
    args = parser.parse_args(argv)

    questions = load_questions(args.questions)
    if not args.pdf.exists():
        # The source document is not part of the repository (see README), so only the
        # structure of the question set can be checked here.
        errors = validate_structure(questions)
        print(f"{len(questions)} questions; {args.pdf} not found, evidence check skipped")
        for e in errors:
            print("ERROR:", e)
        print("OK (structure only)" if not errors else f"{len(errors)} problem(s)")
        return 1 if errors else 0

    texts = page_texts(args.pdf)
    errors = validate_structure(questions, page_count=len(texts)) + verify_evidence(questions, texts)
    answerable = sum(q.answerable for q in questions)
    print(f"{len(questions)} questions ({answerable} answerable, {len(questions) - answerable} refusal), {len(texts)} pages")
    for e in errors:
        print("ERROR:", e)
    shared = ambiguous_elsewhere(questions, texts)
    if shared:
        print(f"note: {len(shared)} answerable questions have the same wording in other annexes (not errors): "
              + ", ".join(f"{k}->{v}" for k, v in shared.items()))
    print("OK" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
