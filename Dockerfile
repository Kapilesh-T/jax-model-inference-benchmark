FROM ubuntu:24.04
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements-runtime-lock.txt .
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements-runtime-lock.txt \
    && /opt/venv/bin/python -m pip check
COPY benchmark.py inference.py serve.py ./
# Create the runtime account before removing unused login utilities.
RUN useradd --create-home --uid 10001 benchmark \
    && apt-get purge -y login passwd \
    && test "$(id -u benchmark)" = 10001 \
    && test "$(id -g benchmark)" != 0 \
    && /opt/venv/bin/python -m pip check
USER 10001
WORKDIR /home/benchmark
ENTRYPOINT ["/opt/venv/bin/python", "/app/benchmark.py"]
