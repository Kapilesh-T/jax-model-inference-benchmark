# Canonical's maintained minimal Python runtime (same Ubuntu release).
FROM ubuntu/python:3.12-24.04_stable@sha256:0510c37ab57ed1912871add1accccba600a6ad3b76e619e80dec34ddf2e881b4 AS runtime-base
FROM ubuntu:24.04@sha256:b70dd3c4c01054b2d52f59986b17a9b070612a0a8eee1bc8a8dde885bd120e18 AS builder
RUN apt-get update && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates zstd libstdc++6
COPY requirements-runtime-lock.txt /tmp/requirements-runtime-lock.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/requirements-runtime-lock.txt \
    && /opt/venv/bin/python -m pip check
COPY --from=runtime-base /var/lib/chisel/manifest.wall /tmp/manifest.wall
COPY scripts/chisel_inventory.py /tmp/chisel_inventory.py
RUN mkdir -p /extra/var/lib/dpkg /tmp/native \
    && cd /tmp/native \
    && apt-get download "libstdc++6=$(dpkg-query -W -f='${Version}' libstdc++6)" \
    && dpkg-deb -x ./*.deb /extra \
    && zstd -dc /tmp/manifest.wall > /tmp/manifest.jsonwall \
    && python3 /tmp/chisel_inventory.py /tmp/manifest.jsonwall ./*.deb /extra/var/lib/dpkg/status

# Assemble a clean root filesystem, excluding the unused vulnerable
# Pebble service manager. A scratch final stage prevents its bytes from
# remaining in any published image layer.
COPY --from=runtime-base / /runtime-root/
RUN test -f /runtime-root/usr/bin/pebble \
    && rm /runtime-root/usr/bin/pebble \
    && test ! -e /runtime-root/usr/bin/pebble \
    && test -x /runtime-root/usr/bin/python3.12

FROM scratch
COPY --from=builder /runtime-root/ /
LABEL org.opencontainers.image.source="https://github.com/Kapilesh-T/jax-model-inference-benchmark"
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/python-deps HOME=/tmp
# Keep the original Chisel manifest and supply a complete scanner-readable
# inventory derived from it plus the extra native package's exact metadata.
COPY --from=builder /extra/ /
COPY --from=builder /opt/venv/lib/python3.12/site-packages/ /opt/python-deps/
COPY benchmark.py /app/
COPY jax_model_inference_benchmark/ /app/jax_model_inference_benchmark/
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["/usr/bin/python3.12", "/app/benchmark.py"]
