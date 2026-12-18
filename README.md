# JAX Model Inference Benchmark

[![CPU tests](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/Kapilesh-T/jax-model-inference-benchmark)](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases)

[Threat model](docs/THREAT_MODEL.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [External GPU evidence](docs/EXTERNAL_GPU_EVIDENCE.md)

AI-assisted educational project aligned with the Google Developers × NVIDIA learning badge **Scale and Serve JAX Models on NVIDIA GPUs**.

## Architecture

Synthetic float32 inputs → NumPy / eager JAX / compiled JAX → correctness comparison → synchronized latency measurement → JSON and CSV reports.

## Quick start

Use Python 3.12 in a virtual environment.

```sh
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output results
python -m pytest -q
```

The benchmark separately records backend initialization, workload placement and compilation, plus median, p95, interquartile range (IQR), throughput, raw samples and environment metadata. Repeat in fresh processes to assess run-to-run variability; a single CI run is not a controlled comparison. CPU development dependencies are pinned in the committed hash-verified lockfile. Python distribution builds additionally use a [hash-locked build toolchain](requirements-build-lock.txt) with no build isolation; see [reproducibility instructions](docs/REPRODUCIBILITY.md).

[Methodology](docs/METHODOLOGY.md) · [Learning guide](docs/LEARNING_GUIDE.md) · [CI evidence](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions)

## Experimental wheel

The [v0.2.0rc2 prerelease](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc2) contains experimental CPU-validated Python distributions. Its release tag points to commit [2a08050](https://github.com/Kapilesh-T/jax-model-inference-benchmark/commit/2a08050a520fa1903ebbbba3c884417768cca3e3), **not** to the current main-branch image/build. The later [package CI run](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50002020151) produced separate artifacts whose SHA-256 digests differ from the prerelease assets. Do not interchange their checksums or claim that rc2 contains later commits. CPU wheel installation was tested in CI; independent reproduction and GPU validation remain pending. See [release provenance](docs/RELEASE_0.2.0.md).

The [v0.2.0rc3 prerelease](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc3) was published on 18 December 2026 for commit [3b2e813](https://github.com/Kapilesh-T/jax-model-inference-benchmark/commit/3b2e813df0e2450f84625937c520159047d4e20c). Its [package workflow](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/50233432708) verified the downloaded release checksums and GHCR digest. Later main-branch changes are not included in the historical rc3 wheel. No signed build attestation or GPU experiment is implied.

The published [v0.2.0rc4](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc4) installs the dedicated `jax_model_inference_benchmark` package instead of generic top-level modules. Source-tree commands remain available through small wrappers; installed users run `jax-benchmark`. Its workflow requires attested build provenance, a scanned and attested registry image, and verification of downloaded files against the original CI manifest. The later v0.2.0rc5 candidate includes dependency updates, bounded HTTP concurrency and repeated CPU runs; consult the [release page](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases) for its actual publication status.

## Local serving demo

Run `python serve.py` and POST a JSON array of eight numbers to `http://127.0.0.1:8000/predict`. The service uses fixed synthetic weights, validates inputs and binds only to loopback. Not production-ready; see [security scope](SECURITY.md).

## GPU experiment

[External NVIDIA benchmark data and analytical L4 estimate](docs/EXTERNAL_GPU_EVIDENCE.md) are available for research context. Neither is a measured result for this repository; no GPU speedup is inferred from third-party training results.

Use a separate compatible NVIDIA GPU environment following https://docs.jax.dev/en/latest/installation.html. Run with `JAX_PLATFORMS=cuda` to avoid silent CPU fallback. Record driver, GPU, package versions and raw reports. Do not reuse CPU dependency pins blindly for CUDA.

## Status

CPU smoke tests and experimental artifacts are tracked in Actions. NVIDIA GPU measurements, controlled comparisons and independent learner validation are pending. No GPU speedup is claimed. This is a synthetic dense layer, not a trained production model.

## Disclosure

Initial implementation and enhancements are AI-assisted. Independent review and reproduction are learning milestones.
