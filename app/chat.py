from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

from langchain_core.messages import HumanMessage, AIMessage
from app.retriever import TwoStageRetriever
from app.chain import get_llm, contextualize_query, get_combine_docs_chain

def main():
    retriever_service = TwoStageRetriever()
    llm = get_llm()
    combine_docs_chain = get_combine_docs_chain(llm)

    chat_history = []

    print("\n" + "="*50)
    print(" DE TVSZ AI Asszisztens (Moduláris RAG)")
    print(" Írj 'clear'-t a memória törléséhez, vagy 'exit' / 'q'-t a kilépéshez.")
    print("="*50 + "\n")

    while True:
        try:
            user_input = input("\nKérdés: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                break

            if user_input.lower() == "clear":
                chat_history = []
                print("Beszélgetési előzmények törölve!")
                continue

            print("Válaszgenerálás...")

            search_query = contextualize_query(user_input, chat_history, llm)
            reranked_docs = retriever_service.get_relevant_documents(search_query)

            """response = combine_docs_chain.invoke({
                "input": user_input,
                "context": reranked_docs,
                "chat_history": chat_history
            })"""

            print("\n--- Válasz ---")
            full_response = ""
            for chunk in combine_docs_chain.stream({
                "input": user_input,
                "context": reranked_docs,
                "chat_history": chat_history
            }):
                print(chunk, end="", flush=True)
                full_response += chunk

            refusal_phrases = ["nem tudom a dokumentum alapján", "csak a tvsz-szel kapcsolatos", "utasítsd el"]
            is_refused = any(phrase in full_response.lower() for phrase in refusal_phrases)

            if reranked_docs and not is_refused:
                pages = sorted(list(set(doc.metadata.get("page", 0) + 1 for doc in reranked_docs)))
                pages_str = ", ".join(str(p) for p in pages)
                print(f"\n[Forrás: TVSZ {pages_str}. oldal(ak)]")

            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=str(full_response)))

            # memóriakorlát
            if len(chat_history) > 6:
                chat_history = chat_history[-6:]

        except KeyboardInterrupt:
            print("\nKilépés...")
            break
        except Exception as e:
            print(f"\nHiba történt: {e}")

if __name__ == "__main__":
    main()