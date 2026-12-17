FROM python:3.12-slim
WORKDIR /app
ENV JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-lock.txt .
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements-lock.txt
COPY benchmark.py inference.py serve.py ./
RUN useradd --create-home --uid 10001 benchmark
USER 10001
ENTRYPOINT ["python", "/app/benchmark.py"]
