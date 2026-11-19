"""Metrics, report building and README injection. Pure Python, no models needed."""
from __future__ import annotations

import re
import statistics
from typing import Iterable, Optional, Sequence

README_START = "<!-- EVAL:START -->"
README_END = "<!-- EVAL:END -->"


def first_rank(pages: Sequence[int], gold: Iterable[int]) -> Optional[int]:
    """1-based position of the first retrieved page that is a gold page, or None."""
    gold = set(gold)
    for position, page in enumerate(pages, start=1):
        if page in gold:
            return position
    return None


def hit_at_k(rank: Optional[int], k: int) -> bool:
    return rank is not None and rank <= k


def rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else 0.0


def mean_reciprocal_rank(ranks: Sequence[Optional[int]]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lower, upper = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (pos - lower)


def _stage(ranks: Sequence[Optional[int]], top_k: int, pool: int) -> dict[str, float]:
    ks = sorted({1, 3, top_k})
    out = {f"hit@{k}": rate([hit_at_k(r, k) for r in ranks]) for k in ks}
    out[f"recall@{pool}"] = rate([hit_at_k(r, pool) for r in ranks])
    out["mrr"] = mean_reciprocal_rank(ranks)
    return out


def build_report(
    rows: Sequence[dict],
    e2e_rows: Optional[Sequence[dict]] = None,
    *,
    top_k: int = 5,
    pool: int = 15,
) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    refusal = [r for r in rows if not r["answerable"]]

    report: dict = {
        "n_answerable": len(answerable),
        "n_refusal": len(refusal),
        "top_k": top_k,
        "pool": pool,
        "vector": _stage([r["vector_rank"] for r in answerable], top_k, pool),
        "rerank": _stage([r["rerank_rank"] for r in answerable], top_k, pool),
        "top1_in_scope": {
            "vector": rate([r["vector_top1_in_scope"] for r in answerable]),
            "rerank": rate([r["rerank_top1_in_scope"] for r in answerable]),
        },
        "latency_ms": {
            "vector_p50": percentile([r["vector_ms"] for r in rows], 50),
            "vector_p95": percentile([r["vector_ms"] for r in rows], 95),
            "rerank_p50": percentile([r["rerank_ms"] for r in rows], 50),
            "rerank_p95": percentile([r["rerank_ms"] for r in rows], 95),
        },
    }

    ans_scores = [r["top_score"] for r in answerable if r.get("top_score") is not None]
    ref_scores = [r["top_score"] for r in refusal if r.get("top_score") is not None]
    if ans_scores and ref_scores:
        report["score_gap"] = {
            "answerable_median": statistics.median(ans_scores),
            "answerable_min": min(ans_scores),
            "out_of_scope_median": statistics.median(ref_scores),
            "out_of_scope_max": max(ref_scores),
        }

    if e2e_rows:
        ans = [r for r in e2e_rows if r["answerable"]]
        ref = [r for r in e2e_rows if not r["answerable"]]
        report["e2e"] = {
            "keyword_hit": rate([bool(r["keyword_hit"]) for r in ans]),
            "false_refusal": rate([r["refused"] for r in ans]),
            "refusal_correct": rate([r["refused"] for r in ref]),
            "latency_p50_ms": percentile([r["total_ms"] for r in e2e_rows], 50),
            "latency_p95_ms": percentile([r["total_ms"] for r in e2e_rows], 95),
            "n_answerable": len(ans),
            "n_refusal": len(ref),
        }
    return report


def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def render_markdown(report: dict) -> str:
    k, pool = report["top_k"], report["pool"]
    cols = [f"hit@{x}" for x in sorted({1, 3, k})] + [f"recall@{pool}"]
    header = "| Stage | " + " | ".join(c.replace("hit", "Hit").replace("recall", "Recall") for c in cols) + " | MRR |"
    sep = "|---" * (len(cols) + 2) + "|"

    def row(label: str, stage: dict) -> str:
        return f"| {label} | " + " | ".join(_pct(stage[c]) for c in cols) + f" | {stage['mrr']:.2f} |"

    lat = report["latency_ms"]
    lines = [
        f"**Retrieval**: {report['n_answerable']} labelled questions, top-k = {k}, candidate pool = {pool}.",
        "",
        header,
        sep,
        row("Vector search only", report["vector"]),
        row("+ cross-encoder reranker", report["rerank"]),
        "",
        f"- Top-1 chunk from the right part of the document (own faculty annex / general rules): "
        f"{_pct(report['top1_in_scope']['vector'])} vector only, {_pct(report['top1_in_scope']['rerank'])} reranked.",
        f"- Latency p50 / p95: vector {lat['vector_p50']:.0f} / {lat['vector_p95']:.0f} ms, "
        f"rerank {lat['rerank_p50']:.0f} / {lat['rerank_p95']:.0f} ms.",
    ]
    gap = report.get("score_gap")
    if gap:
        lines.append(
            f"- Best reranker score: answerable questions median {gap['answerable_median']:.2f} "
            f"(min {gap['answerable_min']:.2f}), out-of-scope questions median {gap['out_of_scope_median']:.2f} "
            f"(max {gap['out_of_scope_max']:.2f}). Use this to choose `RAG_MIN_RERANK_SCORE`."
        )
    e2e = report.get("e2e")
    if e2e:
        lines += [
            "",
            f"**End to end** (Ollama answers, {e2e['n_answerable']} answerable + {e2e['n_refusal']} out-of-scope/injection questions):",
            "",
            f"- Expected keyword present in the answer: {_pct(e2e['keyword_hit'])} (coarse signal, spot-check the JSON output)",
            f"- Wrongly refused answerable questions: {_pct(e2e['false_refusal'])}",
            f"- Correctly refused out-of-scope / injection prompts: {_pct(e2e['refusal_correct'])}",
            f"- Latency p50 / p95: {e2e['latency_p50_ms'] / 1000:.1f} / {e2e['latency_p95_ms'] / 1000:.1f} s",
        ]
    return "\n".join(lines)


def inject_into_readme(readme: str, block: str) -> str:
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.DOTALL)
    if not pattern.search(readme):
        raise ValueError(f"README is missing the {README_START} ... {README_END} markers")
    return pattern.sub(lambda _: f"{README_START}\n{block}\n{README_END}", readme, count=1)
