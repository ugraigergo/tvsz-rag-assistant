"""Interactive chat: ``python -m rag_assistant.cli``."""
from __future__ import annotations

import logging

from .config import Settings
from .models import Turn
from .service import build_default_service
from .text import format_source_line, trim_history


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = Settings.from_env()
    service = build_default_service(settings)
    history: list[Turn] = []

    print("\n" + "=" * 50)
    print(" DE TVSZ AI Asszisztens (Moduláris RAG)")
    print(" Írj 'clear'-t a memória törléséhez, vagy 'exit' / 'q'-t a kilépéshez.")
    print("=" * 50 + "\n")

    while True:
        try:
            user_input = input("\nKérdés: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                break
            if user_input.lower() == "clear":
                history = []
                print("Beszélgetési előzmények törölve!")
                continue

            print("Válaszgenerálás...")
            print("\n--- Válasz ---")
            answer = service.ask(
                user_input, history, on_token=lambda chunk: print(chunk, end="", flush=True)
            )
            if answer.sources and not answer.refused:
                print("\n" + format_source_line(s.page for s in answer.sources))

            history += [Turn("user", user_input), Turn("assistant", answer.text)]
            history = trim_history(history, settings.history_max_messages)
        except (KeyboardInterrupt, EOFError):
            print("\nKilépés...")
            break
        except Exception as exc:  # keep the chat alive on LLM/connection errors
            print(f"\nHiba történt: {exc}")


if __name__ == "__main__":
    main()
