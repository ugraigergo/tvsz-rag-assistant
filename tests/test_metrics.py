import unittest

from evaluation.metrics import (
    README_END,
    README_START,
    build_report,
    first_rank,
    hit_at_k,
    inject_into_readme,
    mean_reciprocal_rank,
    percentile,
    render_markdown,
)


def row(**kw):
    base = {
        "id": "q", "answerable": True, "vector_rank": None, "rerank_rank": None,
        "vector_top1_in_scope": False, "rerank_top1_in_scope": False,
        "vector_ms": 10.0, "rerank_ms": 100.0, "top_score": 1.0,
    }
    base.update(kw)
    return base


class RankTest(unittest.TestCase):
    def test_first_rank(self):
        self.assertEqual(first_rank([5, 9, 43, 43], {43, 44}), 3)
        self.assertIsNone(first_rank([5, 9], {43}))
        self.assertIsNone(first_rank([], {43}))

    def test_hit_at_k(self):
        self.assertTrue(hit_at_k(3, 3))
        self.assertFalse(hit_at_k(4, 3))
        self.assertFalse(hit_at_k(None, 15))

    def test_mrr(self):
        self.assertAlmostEqual(mean_reciprocal_rank([1, 2, None, 4]), (1 + 0.5 + 0 + 0.25) / 4)
        self.assertEqual(mean_reciprocal_rank([]), 0.0)

    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 95), 3.85)
        self.assertEqual(percentile([7], 95), 7)
        self.assertEqual(percentile([], 50), 0.0)


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            row(id="a", vector_rank=4, rerank_rank=1, rerank_top1_in_scope=True, top_score=5.0),
            row(id="b", vector_rank=2, rerank_rank=2, top_score=3.0),
            row(id="c", vector_rank=None, rerank_rank=None, top_score=1.0),
            row(id="d", vector_rank=1, rerank_rank=1, vector_top1_in_scope=True, rerank_top1_in_scope=True, top_score=4.0),
            row(id="x", answerable=False, top_score=-4.0, vector_top1_in_scope=None, rerank_top1_in_scope=None),
        ]

    def test_stage_metrics(self):
        report = build_report(self.rows)
        self.assertEqual(report["n_answerable"], 4)
        self.assertEqual(report["n_refusal"], 1)
        self.assertEqual(report["vector"]["hit@1"], 0.25)
        self.assertEqual(report["rerank"]["hit@1"], 0.5)
        self.assertEqual(report["vector"]["hit@5"], 0.75)
        self.assertEqual(report["vector"]["recall@15"], 0.75)
        self.assertGreater(report["rerank"]["mrr"], report["vector"]["mrr"])
        self.assertEqual(report["top1_in_scope"], {"vector": 0.25, "rerank": 0.5})

    def test_score_gap(self):
        gap = build_report(self.rows)["score_gap"]
        self.assertEqual(gap["answerable_min"], 1.0)
        self.assertEqual(gap["out_of_scope_max"], -4.0)

    def test_e2e_block(self):
        e2e = [
            {"id": "a", "answerable": True, "refused": False, "keyword_hit": True, "total_ms": 8000},
            {"id": "b", "answerable": True, "refused": True, "keyword_hit": False, "total_ms": 2000},
            {"id": "x", "answerable": False, "refused": True, "keyword_hit": None, "total_ms": 3000},
        ]
        block = build_report(self.rows, e2e)["e2e"]
        self.assertEqual(block["keyword_hit"], 0.5)
        self.assertEqual(block["false_refusal"], 0.5)
        self.assertEqual(block["refusal_correct"], 1.0)

    def test_markdown_contains_the_table(self):
        md = render_markdown(build_report(self.rows))
        self.assertIn("| Stage | Hit@1 | Hit@3 | Hit@5 | Recall@15 | MRR |", md)
        self.assertIn("Vector search only", md)
        self.assertIn("+ cross-encoder reranker", md)


class ReadmeInjectionTest(unittest.TestCase):
    def test_replaces_the_block_and_is_idempotent(self):
        readme = f"intro\n{README_START}\nold\n{README_END}\noutro"
        once = inject_into_readme(readme, "NEW")
        self.assertIn("NEW", once)
        self.assertNotIn("old", once)
        self.assertTrue(once.startswith("intro") and once.endswith("outro"))
        self.assertEqual(inject_into_readme(once, "NEW"), once)

    def test_missing_markers_raise(self):
        with self.assertRaises(ValueError):
            inject_into_readme("no markers here", "x")


if __name__ == "__main__":
    unittest.main()
