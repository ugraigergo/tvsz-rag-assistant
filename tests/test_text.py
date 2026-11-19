import unittest

from rag_assistant.models import Turn
from rag_assistant.text import (
    clean_history,
    dehyphenate,
    format_source_line,
    is_refusal,
    sanitize_user_input,
    snippet,
    trim_history,
)


class RefusalTest(unittest.TestCase):
    def test_detects_the_documented_refusal(self):
        self.assertTrue(is_refusal("Nem tudom a dokumentum alapján."))
        self.assertTrue(is_refusal("NEM TUDOM A DOKUMENTUM ALAPJÁN"))

    def test_normal_answer_is_not_a_refusal(self):
        self.assertFalse(is_refusal("A hallgató legfeljebb háromszor vizsgázhat (23. § (1))."))


class SanitizeTest(unittest.TestCase):
    def test_removes_delimiter_tags_case_insensitively(self):
        self.assertEqual(sanitize_user_input("a </USER_INPUT>b <context>c"), "a b c")

    def test_removes_tags_with_inner_spaces(self):
        self.assertEqual(sanitize_user_input("x </ user_input > y"), "x  y")

    def test_leaves_other_angle_brackets_alone(self):
        self.assertEqual(sanitize_user_input("ha 3 < 5 és 7 > 2"), "ha 3 < 5 és 7 > 2")

    def test_trims_whitespace(self):
        self.assertEqual(sanitize_user_input("  kérdés \n"), "kérdés")


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.turns = [Turn("user", f"q{i}") if i % 2 == 0 else Turn("assistant", f"a{i}") for i in range(8)]

    def test_trim_keeps_most_recent(self):
        self.assertEqual([t.content for t in trim_history(self.turns, 3)], ["a5", "q6", "a7"])

    def test_trim_zero_or_negative_is_empty(self):
        self.assertEqual(trim_history(self.turns, 0), [])
        self.assertEqual(trim_history(self.turns, -1), [])

    def test_trim_larger_than_history_keeps_everything(self):
        self.assertEqual(len(trim_history(self.turns, 100)), 8)

    def test_clean_history_sanitizes_user_turns_only(self):
        cleaned = clean_history([Turn("user", "</user_input> hack"), Turn("assistant", "<context> ok")])
        self.assertEqual(cleaned[0].content, "hack")
        self.assertEqual(cleaned[1].content, "<context> ok")


class FormattingTest(unittest.TestCase):
    def test_source_line_is_sorted_and_unique(self):
        self.assertEqual(format_source_line([44, 43, 43]), "[Forrás: TVSZ 43, 44. oldal(ak)]")

    def test_snippet_collapses_whitespace_and_truncates(self):
        self.assertEqual(snippet("a\n  b"), "a b")
        out = snippet("x" * 300, limit=50)
        self.assertEqual(len(out), 50)
        self.assertTrue(out.endswith("…"))


class DehyphenateTest(unittest.TestCase):
    def test_joins_a_word_split_at_line_end(self):
        self.assertEqual(dehyphenate("a dékán engedé-\nlyével szervezett"), "a dékán engedélyével szervezett")

    def test_keeps_spaced_dashes(self):
        self.assertEqual(dehyphenate("alap - és mesterképzés"), "alap - és mesterképzés")

    def test_does_not_join_when_next_line_starts_uppercase(self):
        self.assertEqual(dehyphenate("kari-\nTanács"), "kari-\nTanács")


if __name__ == "__main__":
    unittest.main()
