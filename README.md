# TVSZ RAG Assistant

A Hungarian-language question-answering assistant for the 320-page **Study and Examination Regulations of the University of Debrecen (TVSZ)**. It runs fully locally (Ollama for generation, local embedding and reranking models), answers with the pages it used, and declines questions the document cannot answer.

The document is a good stress test for retrieval: legal Hungarian, deeply cross-referenced, and 14 faculty annexes that repeat many rules almost word for word.

## Features

- **Two-stage retrieval**: dense search (`BAAI/bge-m3` embeddings in Chroma, 15 candidates), then cross-encoder reranking (`BAAI/bge-reranker-base`) down to the 5 best chunks.
- **Follow-up questions**: the conversation history is used to rewrite a follow-up into a standalone search query, including official legal wording (for example *kirúgás* → *jogviszony megszüntetése*).
- **Grounded answers**: the model is instructed to answer only from the retrieved context and to cite the paragraph (§); the API additionally returns the **pages** the chunks came from, with reranker scores.
- **Refuse instead of guess**: out-of-scope questions get "Nem tudom a dokumentum alapján". An optional score threshold (`RAG_MIN_RERANK_SCORE`) refuses without calling the LLM when nothing relevant was retrieved.
- **Prompt-injection hardening**: the question is wrapped in `<user_input>` tags that the prompt treats as data only, and those delimiter tags are stripped from user text so a question cannot close them early.
- **Interfaces**: interactive CLI and a FastAPI service (`POST /ask`, `GET /health`, OpenAPI docs at `/docs`).
- **Evaluation harness** with 37 labelled questions, and 59 unit tests that run without any model.

## Architecture

```mermaid
flowchart LR
  subgraph offline["Offline: python -m rag_assistant.ingest"]
    PDF["TVSZ PDF"] --> LOAD["PDFPlumberLoader"] --> SPLIT["Splitter 500/50 chars"] --> EMB["bge-m3 embeddings"] --> DB[("Chroma index")]
  end
  subgraph online["Online: per question"]
    Q["Question + history"] --> RW["Rewrite to standalone query (Ollama)"] --> VS["Vector search, k=15"]
    DB --> VS
    VS --> RR["Cross-encoder rerank, top 5"] --> GEN["Grounded answer (Ollama, gemma2:2b)"] --> OUT["Answer, refusal flag, page sources, timings"]
    RR -. "optional score threshold" .-> OUT
  end
```

```
rag_assistant/   service.py      orchestration (rewrite -> retrieve -> refuse? -> generate), framework-free
                 retriever.py   two-stage retriever; candidates() and rerank() are separate for evaluation
                 chain.py       Ollama side: query rewriting and answer generation (prompts live here)
                 api.py / cli.py   FastAPI app and interactive chat
                 ingest.py      builds the Chroma index
                 text.py, models.py, config.py   pure helpers, data classes, settings
evaluation/      questions.jsonl, dataset.py (label checks), metrics.py, run.py
tests/           unit tests (stdlib unittest, also runs under pytest)
```

## Quick start (local)

Requirements: the source PDF in `resources/` (see [Source document](#source-document)), [Ollama](https://ollama.com) running locally and Python 3.12 or newer (developed on 3.14; the Docker image uses 3.12). The unit tests also run on Python 3.10.

```bash
ollama pull gemma2:2b

python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch                                       # pick the CPU or CUDA build for your machine
pip install -r requirements.txt

python -m rag_assistant.ingest          # once; downloads the embedding model (~2 GB) and builds chroma_db/
python -m rag_assistant.cli             # interactive chat
uvicorn rag_assistant.api:app           # or the HTTP API on :8000
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Hányszor vizsgázhat a hallgató egy vizsgaidőszakban ugyanabból a tárgyból?"}'
```

The response contains `answer`, `refused`, `standalone_query`, `sources` (page, reranker score, snippet) and `timings_ms` (rewrite, retrieval, generation). Pass earlier turns as `history: [{"role": "user"|"assistant", "content": "..."}]` for follow-ups.

## Docker

```bash
docker compose up -d ollama ollama-pull                       # Ollama + gemma2:2b
docker compose run --rm api python -m rag_assistant.ingest    # build the index once
docker compose up api                                         # http://localhost:8000/docs
```

Model weights and the index are kept in named volumes. The image installs the CPU build of PyTorch; for a GPU, see the comment in `docker-compose.yml`.

## Configuration

All settings have defaults and can be overridden with environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `RAG_LLM_MODEL` | `gemma2:2b` | Ollama model |
| `RAG_OLLAMA_BASE_URL` | unset | Ollama URL if not on localhost |
| `RAG_EMBEDDING_MODEL` / `RAG_RERANKER_MODEL` | `BAAI/bge-m3` / `BAAI/bge-reranker-base` | Retrieval models |
| `RAG_VECTORSTORE_K` / `RAG_RERANK_TOP_K` | `15` / `5` | Candidates fetched / chunks passed to the LLM |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `500` / `50` | Characters; changing them needs `ingest --rebuild` |
| `RAG_MIN_RERANK_SCORE` | unset | Refuse without calling the LLM below this best score |
| `RAG_HISTORY_MAX_MESSAGES` | `6` | Conversation memory |
| `RAG_DEHYPHENATE` | off | Experiment: re-join words split across lines before chunking; needs `ingest --rebuild` |
| `RAG_PDF_PATH`, `RAG_DB_PATH` | `resources/…`, `chroma_db/` | Paths |

## Evaluation

`evaluation/questions.jsonl` holds 37 questions: 13 on the general rules, 18 on the Faculty of Informatics annex, 2 in colloquial phrasing, 2 out-of-scope and 2 prompt-injection prompts. Each answerable question has the page(s) that contain the answer and a verbatim evidence snippet; `python -m evaluation.dataset` checks every snippet against the PDF text, so labels cannot drift from the document (it also runs in CI).

Because faculty annexes repeat each other, a retrieved chunk only counts if it comes from the part of the document the question is about. 11 of the 33 answerable questions have identical wording in another annex, and the report includes the share of top-1 chunks from the right part of the document.

```bash
python -m evaluation.run                           # retrieval: vector search vs. + reranker
python -m evaluation.run --e2e --update-readme     # also run Ollama end to end and refresh the table below
```

<!-- EVAL:START -->
_Not run yet. `python -m evaluation.run --e2e --update-readme` replaces this block with the results table._
<!-- EVAL:END -->

Raw per-question output is written to `evaluation/results/` (git-ignored). The reranker score columns are there to help choose `RAG_MIN_RERANK_SCORE`.

## Tests

```bash
python -m unittest discover -s tests -t .     # or: pytest
```

The tests use fakes for the retriever and the LLM, so they need no models, network or Ollama. The API tests need `fastapi` and `httpx` and are skipped otherwise.

## Known limitations

- **Retrieval does not know the user's faculty.** Many rules appear in several annexes with the same wording. Mention the faculty in the question ("az Informatikai Karon …"); a faculty-aware filter is on the roadmap.
- **Small local model.** `gemma2:2b` can still answer wrongly or ignore an instruction. The § citations in the text are requested by the prompt and not verified; only the returned page sources are guaranteed to come from retrieval.
- **Refusal detection is phrase-based** on the model output (plus the optional score threshold). A paraphrased refusal would be missed.
- **Hyphenated line breaks** in the PDF split words across lines, which hurts embeddings. `RAG_DEHYPHENATE=1` is an opt-in experiment; compare it with the evaluation before relying on it.
- **Retrieval is measured per page, not per chunk**, and the end-to-end keyword check is a coarse signal. Spot-check the JSON output.
- Single-document, demo-grade API: no authentication or rate limiting.

## Roadmap

- Faculty-aware retrieval (restrict to the general part plus one annex).
- Hybrid lexical + dense search for numbers and legal terms.
- Compare chunk sizes and the reranker top-k with the evaluation harness.
- Streaming endpoint.

## Source document

The assistant answers from the official TVSZ of the University of Debrecen (version dated 24 September 2026). The document itself is not redistributed here: download it from the university's website and save it as `resources/de_tvsz_20260924.pdf`, or point `RAG_PDF_PATH` at your own copy before running the ingest.
