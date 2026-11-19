"""Run the evaluation: ``python -m evaluation.run [--e2e] [--update-readme]``.

Retrieval is measured per stage (vector search vs. vector + reranker) from a single pass per
question. ``--e2e`` additionally runs the full pipeline through Ollama.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from rag_assistant.config import ROOT_DIR, Settings
from rag_assistant.text import sanitize_user_input

from .dataset import DEFAULT_QUESTIONS, Question, load_questions, scope_of
from .metrics import build_report, first_rank, inject_into_readme, render_markdown

log = logging.getLogger("evaluation")


def _in_scope(page: int | None, category: str) -> bool | None:
    scope = scope_of(category)
    if page is None or scope is None:
        return None
    return scope[0] <= page <= scope[1]


def retrieval_rows(retriever, questions: list[Question]) -> list[dict]:
    rows = []
    for q in questions:
        query = sanitize_user_input(q.question)
        t0 = time.perf_counter()
        candidates = retriever.candidates(query)
        t1 = time.perf_counter()
        ranked = retriever.rerank(query, candidates)
        t2 = time.perf_counter()

        vector_pages = [h.page for h in candidates]
        rerank_pages = [h.page for h in ranked]
        row = {
            "id": q.id,
            "category": q.category,
            "answerable": q.answerable,
            "vector_ms": (t1 - t0) * 1000,
            "rerank_ms": (t2 - t1) * 1000,
            "top_score": ranked[0].score if ranked else None,
            "vector_pages": vector_pages,
            "rerank_pages": rerank_pages,
            "vector_rank": None,
            "rerank_rank": None,
            "vector_top1_in_scope": None,
            "rerank_top1_in_scope": None,
        }
        if q.answerable:
            row["vector_rank"] = first_rank(vector_pages, q.gold_pages)
            row["rerank_rank"] = first_rank(rerank_pages, q.gold_pages)
            row["vector_top1_in_scope"] = bool(_in_scope(vector_pages[0] if vector_pages else None, q.category))
            row["rerank_top1_in_scope"] = bool(_in_scope(rerank_pages[0] if rerank_pages else None, q.category))
        rows.append(row)
        log.info("%s  vector rank=%s  rerank rank=%s", q.id, row["vector_rank"], row["rerank_rank"])
    return rows


def e2e_rows(service, questions: list[Question]) -> list[dict]:
    rows = []
    for q in questions:
        t0 = time.perf_counter()
        answer = service.ask(q.question)
        total_ms = (time.perf_counter() - t0) * 1000
        lowered = answer.text.lower()
        keyword_hit = None
        if q.answerable:
            keyword_hit = (not answer.refused) and any(k.lower() in lowered for k in q.answer_keywords)
        rows.append(
            {
                "id": q.id,
                "answerable": q.answerable,
                "refused": answer.refused,
                "keyword_hit": keyword_hit,
                "total_ms": total_ms,
                "answer": answer.text,
                "pages": [s.page for s in answer.sources],
            }
        )
        log.info("%s  refused=%s  keyword_hit=%s", q.id, answer.refused, keyword_hit)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "evaluation" / "results")
    parser.add_argument("--e2e", action="store_true", help="also run the full pipeline through Ollama")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    parser.add_argument("--update-readme", action="store_true", help="write the result table into README.md")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = Settings.from_env()
    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]

    from rag_assistant.retriever import TwoStageRetriever

    retriever = TwoStageRetriever(settings)
    retriever.search("bemelegítés")  # first call pays model warm-up; keep it out of the latency numbers
    rows = retrieval_rows(retriever, questions)

    e2e = None
    if args.e2e:
        from rag_assistant.chain import OllamaAnswerer
        from rag_assistant.service import RagService

        e2e = e2e_rows(RagService(retriever, OllamaAnswerer(settings), settings), questions)

    report = build_report(rows, e2e, top_k=settings.rerank_top_k, pool=settings.vectorstore_k)
    markdown = render_markdown(report)

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"results-{datetime.now():%Y%m%d-%H%M%S}.json"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(settings).items()}
    out_file.write_text(
        json.dumps({"config": config, "report": report, "retrieval": rows, "e2e": e2e}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n" + markdown + f"\n\nDetails: {out_file}")

    if args.update_readme:
        readme = ROOT_DIR / "README.md"
        readme.write_text(inject_into_readme(readme.read_text(encoding="utf-8"), markdown), encoding="utf-8")
        print(f"README updated: {readme}")


if __name__ == "__main__":
    main()
