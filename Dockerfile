FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# CPU build of PyTorch keeps the image a few GB smaller; drop the extra index for CUDA.
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

COPY rag_assistant ./rag_assistant
COPY evaluation ./evaluation
COPY resources ./resources

# The embedding/reranker weights (~3 GB) and the Chroma index live in volumes, not in the image.
RUN mkdir -p /models/hf /app/chroma_db && chown -R app:app /models /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "rag_assistant.api:app", "--host", "0.0.0.0", "--port", "8000"]
