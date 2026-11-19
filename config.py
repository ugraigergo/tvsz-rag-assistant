from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = str(BASE_DIR / "resources" / "A DE Tanulmanyi és Vizsgaszabalyzata_20260924.pdf")
DB_PATH = str(BASE_DIR / "chroma_db")

EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

LLM_MODEL_NAME = "gemma2:2b"
LLM_TEMPERATURE = 0

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
VECTORSTORE_K = 15
RERANK_TOP_K = 5