# Build Python dependencies on the same Ubuntu release as the runtime.
FROM ubuntu:24.04 AS builder
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-runtime-lock.txt /tmp/requirements-runtime-lock.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/requirements-runtime-lock.txt \
    && /opt/venv/bin/python -m pip check

# Canonical's maintained minimal Python image; no account-management tools
# from the builder are copied into the runtime.
FROM ubuntu/python:3.12-24.04_stable
ENV JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/python-deps HOME=/tmp
COPY --from=builder /opt/venv/lib/python3.12/site-packages/ /opt/python-deps/
COPY benchmark.py inference.py serve.py /app/
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["/usr/bin/python3.12", "/app/benchmark.py"]
