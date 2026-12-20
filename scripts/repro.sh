#!/usr/bin/env bash
# Fresh Linux x86_64 / Python 3.12 environment; no GPU or model download.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" != "--ci" ]]; then
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
fi
python -m pip check
python -m ruff check .
python -m mypy --strict jax_model_inference_benchmark
if [[ "${1:-}" != "--ci" ]]; then
    python -m coverage run --branch --source=jax_model_inference_benchmark -m pytest -q
    python -m coverage report --fail-under=90
fi
mkdir -p results/repro
cpu="$(python -c 'import os; print(min(os.sched_getaffinity(0)))')"
taskset -c "$cpu" python benchmark.py --repeats 10 --output results/repro/benchmark >/dev/null
taskset -c "$cpu" python -m scripts.train_baseline --output results/repro/baseline.json
taskset -c "$cpu" python -m scripts.eval_robustness --output results/repro/robustness.json
python -m scripts.compare_metrics results/repro/robustness.json docs/results/robustness.json
