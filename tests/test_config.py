import os
import unittest
from pathlib import Path
from unittest import mock

from rag_assistant.config import Settings


def env_without_rag(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_")}
    env.update(extra)
    return env


class SettingsTest(unittest.TestCase):
    def test_defaults_match_the_original_prototype(self):
        s = Settings()
        self.assertEqual((s.chunk_size, s.chunk_overlap), (500, 50))
        self.assertEqual((s.vectorstore_k, s.rerank_top_k), (15, 5))
        self.assertEqual(s.llm_model, "gemma2:2b")
        self.assertIsNone(s.min_rerank_score)
        self.assertFalse(s.dehyphenate)

    def test_from_env_without_variables_equals_defaults(self):
        with mock.patch.dict(os.environ, env_without_rag(), clear=True):
            self.assertEqual(Settings.from_env(), Settings())

    def test_from_env_overrides(self):
        env = env_without_rag(
            RAG_LLM_MODEL="llama3.2:3b",
            RAG_RERANK_TOP_K="3",
            RAG_MIN_RERANK_SCORE="-1.5",
            RAG_DB_PATH="/tmp/idx",
            RAG_OLLAMA_BASE_URL="http://ollama:11434/",
            RAG_DEHYPHENATE="1",
        )
        with mock.patch.dict(os.environ, env, clear=True):
            s = Settings.from_env()
        self.assertEqual(s.llm_model, "llama3.2:3b")
        self.assertEqual(s.rerank_top_k, 3)
        self.assertEqual(s.min_rerank_score, -1.5)
        self.assertEqual(s.db_path, Path("/tmp/idx"))
        self.assertEqual(s.ollama_base_url, "http://ollama:11434")
        self.assertTrue(s.dehyphenate)

    def test_empty_variable_counts_as_unset(self):
        with mock.patch.dict(os.environ, env_without_rag(RAG_LLM_MODEL="", RAG_MIN_RERANK_SCORE=""), clear=True):
            s = Settings.from_env()
        self.assertEqual(s.llm_model, "gemma2:2b")
        self.assertIsNone(s.min_rerank_score)

    def test_invalid_chunking_is_rejected(self):
        with self.assertRaises(ValueError):
            Settings(chunk_size=100, chunk_overlap=100)

    def test_top_k_cannot_exceed_candidate_pool(self):
        with self.assertRaises(ValueError):
            Settings(vectorstore_k=3, rerank_top_k=5)


if __name__ == "__main__":
    unittest.main()
