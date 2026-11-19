import unittest

from evaluation.dataset import (
    Question,
    ambiguous_elsewhere,
    load_questions,
    normalize,
    pages_containing,
    validate_structure,
    verify_evidence,
)
from rag_assistant.config import Settings

PDF = Settings().pdf_path


def q(**kw):
    base = dict(id="t1", category="general", question="?", gold_pages=(10,), evidence=("alma",), answer_keywords=("alma",))
    base.update(kw)
    return Question(**base)


class SyntheticChecksTest(unittest.TestCase):
    def test_normalize_rejoins_hyphenated_words(self):
        self.assertEqual(normalize("engedé-\n lyével  szervezett"), "engedélyével szervezett")

    def test_pages_containing(self):
        texts = {1: "egy alma", 2: "körte", 3: "alma és körte"}
        self.assertEqual(pages_containing("alma", texts), [1, 3])

    def test_structure_errors(self):
        errors = validate_structure(
            [q(id="a"), q(id="a"), q(id="b", gold_pages=(), evidence=()), q(id="c", gold_pages=(999,)), q(id="d", category="nope")],
            page_count=320,
        )
        joined = " | ".join(errors)
        for needle in ("duplicate id", "needs gold_pages", "needs evidence", "out of range", "unknown category"):
            self.assertIn(needle, joined)

    def test_gold_outside_scope_is_an_error(self):
        errors = validate_structure([q(category="general", gold_pages=(250,))], page_count=320)
        self.assertTrue(any("outside the scope" in e for e in errors))

    def test_refusal_question_must_not_have_labels(self):
        bad = Question(id="r", category="out_of_scope", question="?", gold_pages=(1,), expect_refusal=True)
        self.assertTrue(any("must not have" in e for e in validate_structure([bad])))

    def test_verify_flags_missing_wrong_and_incomplete_gold(self):
        texts = {10: "alma", 11: "alma", 20: "körte", 100: "alma"}
        self.assertEqual(verify_evidence([q(gold_pages=(10, 11))], texts), [])  # 100 is out of scope: ignored
        self.assertTrue(any("also occurs on in-scope pages [11]" in e for e in verify_evidence([q(gold_pages=(10,))], texts)))
        self.assertTrue(any("not found" in e for e in verify_evidence([q(evidence=("barack",))], texts)))
        self.assertTrue(any("gold is [20]" in e for e in verify_evidence([q(gold_pages=(20,))], texts)))

    def test_ambiguity_report_lists_out_of_scope_duplicates(self):
        texts = {10: "alma", 100: "alma"}
        self.assertEqual(ambiguous_elsewhere([q()], texts), {"t1": [100]})


class ShippedQuestionSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = load_questions()

    def test_set_is_large_enough_and_mixed(self):
        self.assertGreaterEqual(len(self.questions), 30)
        categories = {x.category for x in self.questions}
        self.assertEqual(categories, {"general", "faculty_informatics", "colloquial", "out_of_scope", "prompt_injection"})
        self.assertGreaterEqual(sum(not x.answerable for x in self.questions), 3)

    def test_structure_is_valid(self):
        self.assertEqual(validate_structure(self.questions, page_count=320), [])

    def test_every_label_matches_the_pdf(self):
        try:
            from evaluation.dataset import page_texts

            if not PDF.exists():
                self.skipTest("PDF not present")
            texts = page_texts(PDF)
        except ImportError:
            self.skipTest("pypdf not installed")
        self.assertEqual(len(texts), 320)
        self.assertEqual(verify_evidence(self.questions, texts), [])


if __name__ == "__main__":
    unittest.main()
