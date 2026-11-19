"""Build the Chroma index from the TVSZ PDF. Run once: ``python -m rag_assistant.ingest``."""
from __future__ import annotations

import argparse
import logging
import shutil

from .config import Settings
from .text import dehyphenate

log = logging.getLogger(__name__)


def index_exists(settings: Settings) -> bool:
    return (settings.db_path / "chroma.sqlite3").exists()


def build_vectorstore(settings: Settings, *, rebuild: bool = False) -> int:
    """Index the PDF and return the number of chunks written.

    Refuses to run on an existing index unless ``rebuild`` is set: Chroma appends, so a second
    run on the same directory would silently store every chunk twice.
    """
    if index_exists(settings):
        if not rebuild:
            raise FileExistsError(
                f"Index already exists at {settings.db_path}. Use --rebuild to recreate it."
            )
        shutil.rmtree(settings.db_path)

    from langchain_chroma import Chroma
    from langchain_community.document_loaders import PDFPlumberLoader
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pages = PDFPlumberLoader(str(settings.pdf_path)).load()
    if settings.dehyphenate:
        for page in pages:
            page.page_content = dehyphenate(page.page_content)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(pages)
    log.info("%d pages -> %d chunks", len(pages), len(chunks))

    Chroma.from_documents(
        documents=chunks,
        embedding=HuggingFaceEmbeddings(model_name=settings.embedding_model),
        persist_directory=str(settings.db_path),
    )
    return len(chunks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="delete and recreate an existing index")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    count = build_vectorstore(Settings.from_env(), rebuild=args.rebuild)
    log.info("Index written: %d chunks", count)


if __name__ == "__main__":
    main()
