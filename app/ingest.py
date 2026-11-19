from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config

def build_vectorstore():

    loader = PDFPlumberLoader(config.PDF_PATH)
    doc = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
        )

    texts = text_splitter.split_documents(doc)

    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)

    vectorstore = Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        persist_directory=config.DB_PATH
    )

if __name__ == "__main__":
   build_vectorstore()