FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements-local.txt setup_voice.py ./
RUN python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu && python -m pip install -r requirements-local.txt
RUN python setup_voice.py
COPY server.py drawing.py dialogue.py digits.pt ./
COPY static ./static
ENV VOX_DB=/tmp/demo.sqlite3
USER 10001
CMD ["sh", "-c", "exec python -m uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080} --limit-concurrency 24 --timeout-keep-alive 3"]
