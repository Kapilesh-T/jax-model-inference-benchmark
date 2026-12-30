# JAX Model Inference Benchmark

An educational CPU inference benchmark plus an offline, small JAX digits classifier and bounded robustness experiment.

<p align="center">
  <a href="https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml"><img src="https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml/badge.svg" alt="CPU CI"></a>
  <a href="https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases"><img src="https://img.shields.io/github/v/release/Kapilesh-T/jax-model-inference-benchmark?display_name=tag" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Kapilesh-T/jax-model-inference-benchmark" alt="License"></a>
</p>

**Project navigation:** [Quick start](#quick-start) · [Architecture](#architecture) · [CLI guide](docs/cli/README.md) · [Developer guide](docs/DEVELOPER_GUIDE.md) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Methodology](docs/METHODOLOGY.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Robustness results](docs/ROBUSTNESS.md) · [Threat model](docs/THREAT_MODEL.md) · [Security policy](SECURITY.md) · [Actions](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions) · [Releases](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases) · [Wiki](https://github.com/Kapilesh-T/jax-model-inference-benchmark/wiki)

**Repository map:** src/ contains the installable package; tests/ contains regression and security-focused tests; scripts/ contains reproducibility and validation entry points; docs/ contains architecture, methodology, results and learning material; .github/workflows/ contains CI and package validation. The [developer architecture guide](docs/DEVELOPER_GUIDE.md) explains module responsibilities and data flow.


**What this demonstrates:** numerical correctness checks, synchronized CPU timings, defensive input validation, and measured model robustness on a toy dataset.

**What this does not demonstrate:** a universal JIT speedup, GPU performance, production security or independent research.

[CPU tests](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/workflows/ci.yml) · [Releases](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases) · [Methodology](docs/METHODOLOGY.md)

[Project site](https://kapilesh-t.github.io/jax-model-inference-benchmark/) · [Project wiki](https://github.com/Kapilesh-T/jax-model-inference-benchmark/wiki)

[Author portfolio — Kapilesh T](https://kapilesh-t.github.io/Kapilesh-T/) · [ORCID — 0009-0007-7786-8739](https://orcid.org/0009-0007-7786-8739)

**Software citation:** Kapilesh T. (2026, December 20). *JAX Model Inference Benchmark (v0.3.0)* [Educational software]. [GitHub release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.3.0). This version is featured as a self-asserted Software work on the ORCID record, with AI-assisted development and CPU-only benchmark scope.

## Hands-on learning note

[First-call vs second-call JAX JIT timing in Google Colab](https://dev.to/kapilesh/jax-jit-on-a-cpu-my-first-call-vs-second-call-timing-experiment-4mmf) — a personal CPU learning exercise on a 256 × 256 matrix recorded about 13.26 ms and 1.33 ms, respectively. The written article is AI-generated from the learner's notebook output. This is separate from the repository's benchmark and CI results; the sample is too small to establish a general performance claim, and cache state was not controlled.

## Architecture

Synthetic float32 inputs → NumPy / eager JAX / compiled JAX → float64 reference correctness comparison → synchronized latency measurement → JSON and CSV reports.

![JAX inference benchmark architecture](assets/visuals/jax-benchmark.png)

*Explanatory workflow diagram, not a captured execution screenshot.*

## Quick start

Use Python 3.12 in a virtual environment on Linux x86_64 for the full development suite. The package intentionally supports only Python 3.12 (the pinned, tested dependency stack); other versions are not validated.

```sh
python -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
python benchmark.py --batch 128 --width 256 --outputs 128 --repeats 200 --output results
python -m pytest -q
```

The benchmark separately records backend initialization, workload placement and compilation, plus median, p95, interquartile range (IQR), throughput, raw samples and environment metadata. Repeat in fresh processes and compare multiple workload sizes; shared CI measurements are exploratory, not controlled hardware comparisons. CPU development dependencies are pinned in the committed hash-verified lockfile. Python distribution builds additionally use a [hash-locked build toolchain](requirements-build-lock.txt) with no build isolation; see [reproducibility instructions](docs/REPRODUCIBILITY.md).

[CLI guide](docs/cli/README.md) · [Developer guide](docs/DEVELOPER_GUIDE.md) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Methodology](docs/METHODOLOGY.md) · [Learning guide](docs/LEARNING_GUIDE.md) · [CI evidence](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions)

## Offline ML security experiment

`bash scripts/repro.sh` runs the locked CPU tests, trains the small classifier and reproduces the bounded adversarial evaluation. See [experiment scope and results](docs/ROBUSTNESS.md), [threat model](docs/THREAT_MODEL.md), and [container rationale](docs/CONTAINER_DECISION.md). The HTTP demo remains synthetic; its serving behavior is not a trained-model deployment.

![Five-seed digits classifier robustness results](docs/results/robustness.svg)

*Existing measured result from the documented toy experiment; see the experiment scope for limitations.*

The top-level Python wrappers retain existing source-tree CLI/import compatibility and contain no duplicate implementations; installed consumers use the package modules. Strict mypy and additional Ruff security/bugbear rules check the package and source tree.

## Source and releases

- [Latest main source ZIP](https://github.com/Kapilesh-T/jax-model-inference-benchmark/archive/refs/heads/main.zip): complete repository for source-code review.
- [Latest validated release](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/latest): versioned Python wheel, source distribution and SHA-256 checksums.

The historical version 0.2.0 incorporates the post-rc5 regression fixes and matched single-logical-CPU benchmark methodology. The earlier [v0.2.0rc5 prerelease](https://github.com/Kapilesh-T/jax-model-inference-benchmark/releases/tag/v0.2.0rc5) is historical. See [release provenance](docs/RELEASE_0.2.0.md) for evidence and [measured CPU results](docs/CPU_RESULTS.md) for experiment limitations. A numbered educational release is not a production-readiness or GPU-speedup claim.

## Local serving demo

Run `python serve.py` and POST a JSON array of eight numbers to `http://127.0.0.1:8000/predict`. The service uses fixed synthetic weights, validates inputs, accepts only local Host headers, limits concurrent workers and binds only to loopback. Not production-ready; see [security scope](SECURITY.md).

## GPU experiment

[External NVIDIA benchmark data and analytical L4 estimate](docs/EXTERNAL_GPU_EVIDENCE.md) are available for research context. Neither is a measured result for this repository; no GPU speedup is inferred from third-party training results.

Use a separate compatible NVIDIA GPU environment following https://docs.jax.dev/en/latest/installation.html. Run with `JAX_PLATFORMS=cuda` to avoid silent CPU fallback. Record driver, GPU, package versions and raw reports. Do not reuse CPU dependency pins blindly for CUDA.

## Status

CPU smoke tests and experiment artifacts are tracked in Actions. A small independent CPU timing exercise is documented above; full benchmark and robustness reproduction by the learner and NVIDIA GPU measurements remain pending. No GPU speedup is claimed.

## Disclosure

Initial implementation and enhancements are AI-assisted. Independent review and reproduction are learning milestones.
