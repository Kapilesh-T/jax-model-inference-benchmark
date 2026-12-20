# JAX Model Inference Benchmark

[![CPU tests](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/Kapilesh-T/jax-model-inference-benchmark)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases)

[Threat model](docs/THREAT_MODEL.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [External GPU evidence](docs/EXTERNAL_GPU_EVIDENCE.md)

- Educational, AI-assisted comparison of NumPy, eager JAX and JIT on a synthetic dense layer.
- CPU-only measured results; deterministic inputs, independent float64 accuracy reference and synchronized latency.
- Linux CI records repeated runs with matched single-logical-CPU affinity; timings are exploratory, not a universal speedup.
- Includes a loopback-only HTTP demo, tests, locked dependencies and experimental packaging.
- No trained model, GPU measurement or adversarial-ML research is claimed.

## Architecture

Synthetic float32 inputs → NumPy / eager JAX / compiled JAX → float64 reference correctness comparison → synchronized latency measurement → JSON and CSV reports.

## Quick start

Use Python 3.12 in a virtual environment. The package intentionally supports only Python 3.12 (the pinned, tested dependency stack); other versions are not validated.

```sh
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output results
python -m pytest -q
```

The benchmark separately records backend initialization, workload placement and compilation, plus median, p95, interquartile range (IQR), throughput, raw samples and environment metadata. Repeat in fresh processes and compare multiple workload sizes; shared CI measurements are exploratory, not controlled hardware comparisons. CPU development dependencies are pinned in the committed hash-verified lockfile. Python distribution builds additionally use a [hash-locked build toolchain](requirements-build-lock.txt) with no build isolation; see [reproducibility instructions](docs/REPRODUCIBILITY.md).

[Methodology](docs/METHODOLOGY.md) · [Learning guide](docs/LEARNING_GUIDE.md) · [CI evidence](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions)

## Source and releases

- [Latest main source ZIP](https://github.com/Kapilesh-T/jax-model-inference-benchmark/archive/refs/heads/main.zip): complete repository for source-code review.
- [Latest validated release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/latest): versioned Python wheel, source distribution and SHA-256 checksums.

Version 0.2.0 incorporates the post-rc5 regression fixes and matched single-logical-CPU benchmark methodology. The earlier [v0.2.0rc5 prerelease](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc5) is historical. See [release provenance](docs/RELEASE_0.2.0.md) for evidence and [measured CPU results](docs/CPU_RESULTS.md) for experiment limitations. A numbered educational release is not a production-readiness or GPU-speedup claim.

## Local serving demo

Run `python serve.py` and POST a JSON array of eight numbers to `http://127.0.0.1:8000/predict`. The service uses fixed synthetic weights, validates inputs, accepts only local Host headers, limits concurrent workers and binds only to loopback. Not production-ready; see [security scope](SECURITY.md).

## GPU experiment

[External NVIDIA benchmark data and analytical L4 estimate](docs/EXTERNAL_GPU_EVIDENCE.md) are available for research context. Neither is a measured result for this repository; no GPU speedup is inferred from third-party training results.

Use a separate compatible NVIDIA GPU environment following https://docs.jax.dev/en/latest/installation.html. Run with `JAX_PLATFORMS=cuda` to avoid silent CPU fallback. Record driver, GPU, package versions and raw reports. Do not reuse CPU dependency pins blindly for CUDA.

## Status

CPU smoke tests and experimental artifacts are tracked in Actions. NVIDIA GPU measurements, controlled comparisons and independent learner validation are pending. No GPU speedup is claimed. This is a synthetic dense layer, not a trained production model.

## Disclosure

Initial implementation and enhancements are AI-assisted. Independent review and reproduction are learning milestones.
