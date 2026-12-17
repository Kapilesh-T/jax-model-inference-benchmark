FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get upgrade -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-runtime-lock.txt .
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements-runtime-lock.txt
RUN python -m pip check
COPY benchmark.py inference.py serve.py ./
RUN useradd --create-home --uid 10001 benchmark
USER 10001
WORKDIR /home/benchmark
ENTRYPOINT ["python", "/app/benchmark.py"]
