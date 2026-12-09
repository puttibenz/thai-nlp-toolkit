FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/outputs \
    CHECKPOINT_NAME=checkpoint_best \
    PORT=8000

WORKDIR /app

# Install CPU-only PyTorch first for smaller image & better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy only runtime packages needed for inference
COPY configs/ ./configs/
COPY inference/ ./inference/
COPY model/ ./model/
COPY tokenizer/ ./tokenizer/

# Run as non-root user with writable default checkpoint directory
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/outputs && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "inference.api:app", "--host", "0.0.0.0", "--port", "8000"]
