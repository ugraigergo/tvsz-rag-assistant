from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from sentence_transformers import CrossEncoder
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import config

class TwoStageRetriever:
    def __init__(self):
        print("1. Beágyazó modell és ChromaDB betöltése...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME 
        )
        self.vectorstore = Chroma(
            persist_directory=config.DB_PATH,
            embedding_function=self.embeddings
        )
        self.base_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": config.VECTORSTORE_K}
        )

        print("2. BGE Reranker modell betöltése...")
        self.reranker = CrossEncoder(
            config.RERANKER_MODEL_NAME
        )

    def get_relevant_documents(self, query: str):
        # 1. Elsődleges lekrdezés a vektoradatbázisból (K=15)
        initial_docs = self.base_retriever.invoke(query)
        if not initial_docs:
            return []

        # 2. Újrarangsorolás Rerankerrel
        pairs = [[query, doc.page_content] for doc in initial_docs]
        scores = self.reranker.predict(pairs)

        scored_docs = list(zip(scores, initial_docs))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        # A top_k legrelevánsabb szelet visszaadása
        return [doc for score, doc in scored_docs[:config.RERANK_TOP_K]]