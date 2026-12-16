# JAX Model Inference Benchmark

[![CPU tests](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/Kapilesh-T/jax-model-inference-benchmark)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases)

[Threat model](docs/THREAT_MODEL.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [External GPU evidence](docs/EXTERNAL_GPU_EVIDENCE.md)

AI-assisted educational project aligned with the Google Developers × NVIDIA learning badge **Scale and Serve JAX Models on NVIDIA GPUs**.

## Architecture

Synthetic float32 inputs → NumPy / eager JAX / compiled JAX → correctness comparison → synchronized latency measurement → JSON and CSV reports.

## Quick start

Use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 20 --output results
python -m pytest -q
```

The benchmark records compilation, device transfer, median and p95 warm latency, throughput, raw samples and environment metadata. Top-level CPU dependencies are pinned; a full transitive lock is pending.

[Methodology](docs/METHODOLOGY.md) · [Learning guide](docs/LEARNING_GUIDE.md) · [CI evidence](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions)

## Local serving demo

Run `python serve.py` and POST a JSON array of eight numbers to `http://127.0.0.1:8000/predict`. The service uses fixed synthetic weights, validates inputs and binds only to loopback. Not production-ready; see [security scope](SECURITY.md).

## GPU experiment

Use a separate compatible NVIDIA GPU environment following https://docs.jax.dev/en/latest/installation.html. Run with `JAX_PLATFORMS=cuda` to avoid silent CPU fallback. Record driver, GPU, package versions and raw reports. Do not reuse CPU dependency pins blindly for CUDA.

## Status

CPU smoke tests and experimental artifacts are tracked in Actions. NVIDIA GPU measurements, controlled comparisons and independent learner validation are pending. No GPU speedup is claimed. This is a synthetic dense layer, not a trained production model.

## Disclosure

Initial implementation and enhancements are AI-assisted. Independent review and reproduction are learning milestones.
